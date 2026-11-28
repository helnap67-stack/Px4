// =============================================================================
//  PX 4 - chess engine (C++17)                        drop-in successor of PX 3
//
//  * Bitboards + magic bitboards, incremental Zobrist/PST/phase
//  * Negamax PVS, TT (4-way buckets, aging), aspiration windows
//  * Null move, RFP, razoring, LMR, LMP, futility, SEE pruning, singular ext.,
//    IIR, check extension, quiescence with SEE + delta pruning
//  * Move ordering: TT, SEE-captures, capture history, killers, counter move,
//    butterfly + continuation history (1 & 2 ply)
//  * Eval: tapered PeSTO PST + pawn hash (passed/doubled/isolated/connected),
//    mobility, outposts, bishop pair, rook files/7th, king safety (zone attack
//    units + pawn shield), threats, drawish-endgame scaling, style weights
//
//  Build (native UCI):  g++ -O3 -march=native -DNDEBUG -std=c++17 px4.cpp -o px4
//  Build (WASM)      :  see build_wasm.sh  (same ABI as PX 3: px_init/px_io/px_search/px_perft)
// =============================================================================
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#ifndef __wasm__
#include <cstdio>
#include <chrono>
#include <string>
#include <sstream>
#include <iostream>
#endif

typedef uint64_t U64;
typedef uint16_t Move;
#define AI inline __attribute__((always_inline))

#ifndef PX_TT_MB
#ifdef __wasm__
#define PX_TT_MB 16
#else
#define PX_TT_MB 64
#endif
#endif

namespace px {

constexpr int WHITE = 0, BLACK = 1;
enum { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };
constexpr int NOPC = 12;
AI constexpr int mk(int t, int c) { return t * 2 + c; }

constexpr U64 FILE_A = 0x0101010101010101ULL, FILE_H = FILE_A << 7;
constexpr U64 RANK_1 = 0xFFULL, RANK_2 = RANK_1 << 8, RANK_3 = RANK_1 << 16, RANK_6 = RANK_1 << 40,
              RANK_7 = RANK_1 << 48, RANK_8 = RANK_1 << 56;

AI int lsb(U64 b) { return __builtin_ctzll(b); }
AI int popcnt(U64 b) { return __builtin_popcountll(b); }
AI int poplsb(U64 &b) { int s = lsb(b); b &= b - 1; return s; }
AI U64 bit(int s) { return 1ULL << s; }

// ---------------------------------------------------------------- time
#ifdef __wasm__
extern "C" __attribute__((import_module("env"), import_name("px_now"))) double px_now(void);
static AI double nowMs() { return px_now(); }
#else
static AI double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#endif

// ---------------------------------------------------------------- tables
U64 knightAtt[64], kingAtt[64], pawnAtt[2][64], betweenBB[64][64], lineBB[64][64];
U64 fwdFile[2][64], passedMask[2][64], adjFiles[8];
struct Magic { U64 mask, magic; U64 *att; int shift; };
Magic rM[64], bM[64];
U64 rTable[102400], bTable[5248];
U64 zPc[12][64], zCastle[16], zEp[8], zSide;
int MGT[12][64], EGT[12][64];
const int PH[6] = {0, 1, 1, 2, 4, 0};
const int SEEV[6] = {100, 320, 330, 500, 900, 0};
int lmrT[64][64];
bool inited = false;

AI U64 rookAtt(int s, U64 o) { const Magic &m = rM[s]; return m.att[((o & m.mask) * m.magic) >> m.shift]; }
AI U64 bishopAtt(int s, U64 o) { const Magic &m = bM[s]; return m.att[((o & m.mask) * m.magic) >> m.shift]; }

static U64 slide(int sq, U64 occ, bool rook) {
    static const int rd[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}}, bd[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    U64 r = 0; const int(*d)[2] = rook ? rd : bd;
    for (int i = 0; i < 4; i++) {
        int f = (sq & 7) + d[i][0], k = (sq >> 3) + d[i][1];
        while (f >= 0 && f < 8 && k >= 0 && k < 8) {
            int s = k * 8 + f; r |= bit(s); if (occ & bit(s)) break; f += d[i][0]; k += d[i][1];
        }
    }
    return r;
}

struct Rng {
    U64 s; explicit Rng(U64 x) : s(x) {}
    U64 next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 2685821657736338717ULL; }
    U64 sparse() { return next() & next() & next(); }
};

static void initMagics(bool rook) {
    Magic *M = rook ? rM : bM; U64 *table = rook ? rTable : bTable;
    static U64 occ[4096], ref[4096], att[4096]; static int epoch[4096];
    static const int seeds[8] = {728, 10316, 55013, 32803, 12281, 15100, 16645, 255};
    int size = 0, cnt = 0;
    for (int s = 0; s < 64; s++) {
        int f = s & 7, r = s >> 3;
        U64 edges = ((RANK_1 | RANK_8) & ~(RANK_1 << (8 * r))) | ((FILE_A | FILE_H) & ~(FILE_A << f));
        Magic &m = M[s];
        m.mask = slide(s, 0, rook) & ~edges; m.shift = 64 - popcnt(m.mask);
        m.att = (s == 0) ? table : M[s - 1].att + size;
        size = 0; U64 b = 0;
        do { occ[size] = b; ref[size] = slide(s, b, rook); size++; b = (b - m.mask) & m.mask; } while (b);
        Rng rng(seeds[r]);
        std::memset(epoch, 0, sizeof(epoch));
        for (int i = 0; i < size;) {
            do m.magic = rng.sparse(); while (popcnt((m.magic * m.mask) >> 56) < 6);
            for (++cnt, i = 0; i < size; ++i) {
                int idx = (int)((occ[i] * m.magic) >> m.shift);
                if (epoch[idx] < cnt) { epoch[idx] = cnt; att[idx] = ref[i]; }
                else if (att[idx] != ref[i]) break;
            }
        }
        for (int i = 0; i < size; i++) m.att[(occ[i] * m.magic) >> m.shift] = ref[i];
    }
}

// PeSTO tables (a8-first, white's view)
static const int mgV[6] = {82, 337, 365, 477, 1025, 0}, egV[6] = {94, 281, 297, 512, 936, 0};
static const int mgP[6][64] = {
 {0,0,0,0,0,0,0,0, 98,134,61,95,68,126,34,-11, -6,7,26,31,65,56,25,-20, -14,13,6,21,23,12,17,-23, -27,-2,-5,12,17,6,10,-25, -26,-4,-4,-10,3,3,33,-12, -35,-1,-20,-23,-15,24,38,-22, 0,0,0,0,0,0,0,0},
 {-167,-89,-34,-49,61,-97,-15,-107, -73,-41,72,36,23,62,7,-17, -47,60,37,65,84,129,73,44, -9,17,19,53,37,69,18,22, -13,4,16,13,28,19,21,-8, -23,-9,12,10,19,17,25,-16, -29,-53,-12,-3,-1,18,-14,-19, -105,-21,-58,-33,-17,-28,-19,-23},
 {-29,4,-82,-37,-25,-42,7,-8, -26,16,-18,-13,30,59,18,-47, -16,37,43,40,35,50,37,-2, -4,5,19,50,37,37,7,-2, -6,13,13,26,34,12,10,4, 0,15,15,15,14,27,18,10, 4,15,16,0,7,21,33,1, -33,-3,-14,-21,-13,-12,-39,-21},
 {32,42,32,51,63,9,31,43, 27,32,58,62,80,67,26,44, -5,19,26,36,17,45,61,16, -24,-11,7,26,24,35,-8,-20, -36,-26,-12,-1,9,-7,6,-23, -45,-25,-16,-17,3,0,-5,-33, -44,-16,-20,-9,-1,11,-6,-71, -19,-13,1,17,16,7,-37,-26},
 {-28,0,29,12,59,44,43,45, -24,-39,-5,1,-16,57,28,54, -13,-17,7,8,29,56,47,57, -27,-27,-16,-16,-1,17,-2,1, -9,-26,-9,-10,-2,-4,3,-3, -14,2,-11,-2,-5,2,14,5, -35,-8,11,2,8,15,-3,1, -1,-18,-9,10,-15,-25,-31,-50},
 {-65,23,16,-15,-56,-34,2,13, 29,-1,-20,-7,-8,-4,-38,-29, -9,24,2,-16,-20,6,22,-22, -17,-20,-12,-27,-30,-25,-14,-36, -49,-1,-27,-39,-46,-44,-33,-51, -14,-14,-22,-46,-44,-30,-15,-27, 1,7,-8,-64,-43,-16,9,8, -15,36,12,-54,8,-28,24,14}};
static const int egP[6][64] = {
 {0,0,0,0,0,0,0,0, 178,173,158,134,147,132,165,187, 94,100,85,67,56,53,82,84, 32,24,13,5,-2,4,17,17, 13,9,-3,-7,-7,-8,3,-1, 4,7,-6,1,0,-5,-1,-8, 13,8,8,10,13,0,2,-7, 0,0,0,0,0,0,0,0},
 {-58,-38,-13,-28,-31,-27,-63,-99, -25,-8,-25,-2,-9,-25,-24,-52, -24,-20,10,9,-1,-9,-19,-41, -17,3,22,22,22,11,8,-18, -18,-6,16,25,16,17,4,-18, -23,-3,-1,15,10,-3,-20,-22, -42,-20,-10,-5,-2,-20,-23,-44, -29,-51,-23,-15,-22,-18,-50,-64},
 {-14,-21,-11,-8,-7,-9,-17,-24, -8,-4,7,-12,-3,-13,-4,-14, 2,-8,0,-1,-2,6,0,4, -3,9,12,9,14,10,3,2, -6,3,13,19,7,10,-3,-9, -12,-3,8,10,13,3,-7,-15, -14,-18,-7,-1,4,-9,-15,-27, -23,-9,-23,-5,-9,-16,-5,-17},
 {13,10,18,15,12,12,8,5, 11,13,13,11,-3,3,8,3, 7,7,7,5,4,-3,-5,-3, 4,3,13,1,2,1,-1,2, 3,5,8,4,-5,-6,-8,-11, -4,0,-5,-1,-7,-12,-8,-16, -6,-6,0,2,-9,-9,-11,-3, -9,2,3,-1,-5,-13,4,-20},
 {-9,22,22,27,27,19,10,20, -17,20,32,41,58,25,30,0, -20,6,9,49,47,35,19,9, 3,22,24,45,57,40,57,36, -18,28,19,47,31,34,39,23, -16,-27,15,6,9,17,10,5, -22,-23,-30,-16,-16,-23,-36,-32, -33,-28,-22,-43,-5,-32,-20,-41},
 {-74,-35,-18,-18,-11,15,4,-17, -12,17,14,17,17,38,23,11, 10,17,23,15,20,45,44,13, -8,22,24,27,26,33,26,3, -18,-4,21,24,27,23,9,-11, -19,-3,11,21,23,16,7,-9, -27,-11,4,13,14,4,-5,-17, -53,-34,-21,-11,-28,-14,-24,-43}};

void initTables() {
    if (inited) return; inited = true;
    initMagics(true); initMagics(false);
    for (int s = 0; s < 64; s++) {
        int f = s & 7, r = s >> 3; U64 n = 0, k = 0;
        static const int nd[8][2] = {{1,2},{2,1},{-1,2},{-2,1},{1,-2},{2,-1},{-1,-2},{-2,-1}};
        for (auto &d : nd) { int ff = f + d[0], rr = r + d[1]; if (ff >= 0 && ff < 8 && rr >= 0 && rr < 8) n |= bit(rr * 8 + ff); }
        for (int df = -1; df <= 1; df++) for (int dr = -1; dr <= 1; dr++) {
            if (!df && !dr) continue; int ff = f + df, rr = r + dr;
            if (ff >= 0 && ff < 8 && rr >= 0 && rr < 8) k |= bit(rr * 8 + ff);
        }
        knightAtt[s] = n; kingAtt[s] = k;
        U64 pw = 0, pb = 0;
        if (r < 7) { if (f > 0) pw |= bit(s + 7); if (f < 7) pw |= bit(s + 9); }
        if (r > 0) { if (f > 0) pb |= bit(s - 9); if (f < 7) pb |= bit(s - 7); }
        pawnAtt[WHITE][s] = pw; pawnAtt[BLACK][s] = pb;
    }
    for (int a = 0; a < 64; a++) for (int b = 0; b < 64; b++) {
        betweenBB[a][b] = lineBB[a][b] = 0;
        for (int rk = 0; rk < 2; rk++) {
            bool rook = rk == 0;
            if (slide(a, 0, rook) & bit(b)) {
                lineBB[a][b] = (slide(a, 0, rook) & slide(b, 0, rook)) | bit(a) | bit(b);
                betweenBB[a][b] = slide(a, bit(b), rook) & slide(b, bit(a), rook);
            }
        }
    }
    for (int f = 0; f < 8; f++) adjFiles[f] = (f > 0 ? FILE_A << (f - 1) : 0) | (f < 7 ? FILE_A << (f + 1) : 0);
    for (int s = 0; s < 64; s++) {
        int f = s & 7, r = s >> 3; U64 w = 0, b = 0;
        for (int rr = r + 1; rr < 8; rr++) w |= bit(rr * 8 + f);
        for (int rr = r - 1; rr >= 0; rr--) b |= bit(rr * 8 + f);
        fwdFile[WHITE][s] = w; fwdFile[BLACK][s] = b;
        U64 wm = 0, bm = 0;
        for (int rr = r + 1; rr < 8; rr++) wm |= (FILE_A << f | adjFiles[f]) & (RANK_1 << (8 * rr));
        for (int rr = r - 1; rr >= 0; rr--) bm |= (FILE_A << f | adjFiles[f]) & (RANK_1 << (8 * rr));
        passedMask[WHITE][s] = wm; passedMask[BLACK][s] = bm;
    }
    Rng rng(0x9E3779B97F4A7C15ULL);
    for (int p = 0; p < 12; p++) for (int s = 0; s < 64; s++) zPc[p][s] = rng.next();
    for (int i = 0; i < 16; i++) zCastle[i] = rng.next();
    for (int i = 0; i < 8; i++) zEp[i] = rng.next();
    zSide = rng.next();
    for (int t = 0; t < 6; t++) for (int s = 0; s < 64; s++) {
        MGT[mk(t, 0)][s] = mgV[t] + mgP[t][s ^ 56]; EGT[mk(t, 0)][s] = egV[t] + egP[t][s ^ 56];
        MGT[mk(t, 1)][s] = mgV[t] + mgP[t][s];      EGT[mk(t, 1)][s] = egV[t] + egP[t][s];
    }
    for (int d = 1; d < 64; d++) for (int m = 1; m < 64; m++) lmrT[d][m] = (int)(0.75 + std::log((double)d) * std::log((double)m) / 2.25);
}

// ---------------------------------------------------------------- position
enum { QUIET = 0, DOUBLE = 1, KSC = 2, QSC = 3, CAPTURE = 4, EP = 5 };  // 8..11 promo, 12..15 promo-capture
AI int mfrom(Move m) { return m & 63; }
AI int mto(Move m) { return (m >> 6) & 63; }
AI int mflag(Move m) { return m >> 12; }
AI Move mkMove(int f, int t, int fl) { return (Move)(f | (t << 6) | (fl << 12)); }
AI bool isNoisy(Move m) { return mflag(m) & 12; }
constexpr Move NULLMV = 0xFFFF;

constexpr int STK_N = 1024;
struct State {
    U64 key, pawnKey, checkers, pinned;
    int mg, eg, phase, castle, ep, rule50, captured; bool epk;
};
static const int castleMask[64] = {
    13,15,15,15,12,15,15,14, 15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15, 7,15,15,15,3,15,15,11};
// bits: WK=1 WQ=2 BK=4 BQ=8 ; a1 clears WQ(2)->13, e1 clears 3->12, h1 clears WK->14, a8 clears BQ->7, e8 clears 12->3, h8 clears BK->11

struct MoveList { Move mv[256]; int sc[256]; int n = 0; };

struct Position {
    U64 bb[12], col[2], occ; int board[64]; int stm; State stk[STK_N]; int sp;
    AI const State &st() const { return stk[sp]; }
    AI U64 pcs(int t) const { return bb[t * 2] | bb[t * 2 + 1]; }
    AI U64 pcs(int t, int c) const { return bb[t * 2 + c]; }
    AI int kingSq(int c) const { return lsb(bb[KING * 2 + c]); }
    AI U64 checkers() const { return stk[sp].checkers; }
    AI bool hasNonPawn(int c) const { return col[c] & ~(bb[PAWN * 2 + c] | bb[KING * 2 + c]); }

    AI U64 attackersTo(int sq, U64 o) const {
        return (pawnAtt[BLACK][sq] & bb[PAWN * 2]) | (pawnAtt[WHITE][sq] & bb[PAWN * 2 + 1]) | (knightAtt[sq] & pcs(KNIGHT)) |
               (kingAtt[sq] & pcs(KING)) | (rookAtt(sq, o) & (pcs(ROOK) | pcs(QUEEN))) | (bishopAtt(sq, o) & (pcs(BISHOP) | pcs(QUEEN)));
    }
    AI bool attacked(int sq, int by) const { return attackersTo(sq, occ) & col[by]; }

    U64 blockers(int kc, int bc) const {  // pieces of colour bc shielding king of colour kc from enemy sliders
        int k = kingSq(kc), e = kc ^ 1; U64 sn = ((rookAtt(k, 0) & (pcs(ROOK) | pcs(QUEEN))) | (bishopAtt(k, 0) & (pcs(BISHOP) | pcs(QUEEN)))) & col[e], r = 0;
        while (sn) { int s = poplsb(sn); U64 b = betweenBB[k][s] & occ; if (b && !(b & (b - 1))) r |= b & col[bc]; }
        return r;
    }
    void refresh(State &s) { s.checkers = attackersTo(kingSq(stm), occ) & col[stm ^ 1]; s.pinned = blockers(stm, stm); }

    // raw piece ops
    AI void rawAdd(int pc, int sq) { bb[pc] |= bit(sq); col[pc & 1] |= bit(sq); occ |= bit(sq); board[sq] = pc; }
    AI void rawRem(int pc, int sq) { bb[pc] &= ~bit(sq); col[pc & 1] &= ~bit(sq); occ &= ~bit(sq); board[sq] = NOPC; }
    AI void rawMove(int pc, int f, int t) { U64 x = bit(f) | bit(t); bb[pc] ^= x; col[pc & 1] ^= x; occ ^= x; board[f] = NOPC; board[t] = pc; }
    AI void inc(State &n, int pc, int sq, int sg) {  // sg=+1 add, -1 remove
        int c = (pc & 1) ? -1 : 1; n.key ^= zPc[pc][sq]; n.mg += sg * c * MGT[pc][sq]; n.eg += sg * c * EGT[pc][sq]; n.phase += sg * PH[pc >> 1];
        if ((pc >> 1) == PAWN) n.pawnKey ^= zPc[pc][sq];
    }

    void clear() { std::memset(bb, 0, sizeof bb); col[0] = col[1] = occ = 0; for (int i = 0; i < 64; i++) board[i] = NOPC; stm = 0; sp = 0; }
    void finalize(int castle, int ep, int rule50) {  // computes keys etc. of stk[sp]
        State &s = stk[sp]; s.key = s.pawnKey = 0; s.mg = s.eg = s.phase = 0; s.castle = castle; s.ep = ep; s.rule50 = rule50; s.captured = NOPC; s.epk = false;
        for (int q = 0; q < 64; q++) if (board[q] != NOPC) inc(s, board[q], q, 1);
        s.key ^= zCastle[castle]; if (stm) s.key ^= zSide;
        if (ep >= 0 && (pawnAtt[stm ^ 1][ep] & bb[PAWN * 2 + stm])) { s.epk = true; s.key ^= zEp[ep & 7]; }
        refresh(s);
    }
    // key only (for the repetition history)
    U64 quickKey() const { return stk[sp].key; }

    void doMove(Move m) {
        State &o = stk[sp]; State &n = stk[sp + 1]; n = o; sp++;
        int us = stm, them = us ^ 1, from = mfrom(m), to = mto(m), fl = mflag(m), pc = board[from], pt = pc >> 1;
        n.captured = NOPC; n.rule50 = o.rule50 + 1;
        if (o.epk) n.key ^= zEp[o.ep & 7];
        n.ep = -1; n.epk = false;
        if (fl & 4) {
            int cs = (fl == EP) ? (to ^ 8) : to, cap = board[cs]; n.captured = cap;
            rawRem(cap, cs); inc(n, cap, cs, -1); n.rule50 = 0;
        }
        if (fl & 8) {
            rawRem(pc, from); inc(n, pc, from, -1); int np = mk(KNIGHT + (fl & 3), us); rawAdd(np, to); inc(n, np, to, 1); n.rule50 = 0;
        } else {
            rawMove(pc, from, to); inc(n, pc, from, -1); inc(n, pc, to, 1);
            if (pt == PAWN) {
                n.rule50 = 0;
                if (fl == DOUBLE) { n.ep = (from + to) >> 1; if (pawnAtt[us][n.ep] & bb[PAWN * 2 + them]) { n.epk = true; n.key ^= zEp[n.ep & 7]; } }
            }
        }
        if (fl == KSC || fl == QSC) {
            int rf = fl == KSC ? to + 1 : to - 2, rt = fl == KSC ? to - 1 : to + 1, rp = mk(ROOK, us);
            rawMove(rp, rf, rt); inc(n, rp, rf, -1); inc(n, rp, rt, 1);
        }
        int nc = o.castle & castleMask[from] & castleMask[to]; n.key ^= zCastle[o.castle] ^ zCastle[nc]; n.castle = nc;
        stm = them; n.key ^= zSide; refresh(n);
    }
    void undoMove(Move m) {
        State &n = stk[sp]; sp--; stm ^= 1; int us = stm, from = mfrom(m), to = mto(m), fl = mflag(m);
        if (fl & 8) { rawRem(mk(KNIGHT + (fl & 3), us), to); rawAdd(mk(PAWN, us), from); }
        else rawMove(board[to], to, from);
        if (fl == KSC) rawMove(mk(ROOK, us), to - 1, to + 1);
        else if (fl == QSC) rawMove(mk(ROOK, us), to + 1, to - 2);
        if (fl & 4) rawAdd(n.captured, fl == EP ? (to ^ 8) : to);
    }
    void doNull() {
        State &o = stk[sp]; State &n = stk[sp + 1]; n = o; sp++;
        if (o.epk) n.key ^= zEp[o.ep & 7];
        n.ep = -1; n.epk = false; n.rule50 = o.rule50 + 1; n.captured = NOPC; stm ^= 1; n.key ^= zSide; n.checkers = 0; n.pinned = blockers(stm, stm);
    }
    void undoNull() { sp--; stm ^= 1; }

    bool legal(Move m) const {
        int us = stm, them = us ^ 1, from = mfrom(m), to = mto(m), fl = mflag(m), ksq = kingSq(us); const State &s = stk[sp];
        if (fl == EP) {
            int cap = to ^ 8; U64 o = (occ ^ bit(from) ^ bit(cap)) | bit(to);
            if ((knightAtt[ksq] & bb[KNIGHT * 2 + them]) || (pawnAtt[us][ksq] & bb[PAWN * 2 + them] & ~bit(cap))) return false;
            return !(rookAtt(ksq, o) & (bb[ROOK * 2 + them] | bb[QUEEN * 2 + them])) && !(bishopAtt(ksq, o) & (bb[BISHOP * 2 + them] | bb[QUEEN * 2 + them]));
        }
        if ((board[from] >> 1) == KING) {
            if (fl == KSC || fl == QSC) return true;
            return !(attackersTo(to, occ ^ bit(from)) & col[them]);
        }
        if (s.checkers) {
            if (s.checkers & (s.checkers - 1)) return false;
            int cs = lsb(s.checkers); if (!((betweenBB[ksq][cs] | bit(cs)) & bit(to))) return false;
        }
        return !(s.pinned & bit(from)) || (lineBB[from][to] & bit(ksq));
    }
    bool givesCheck(Move m, U64 dc) {
        int us = stm, from = mfrom(m), to = mto(m), fl = mflag(m), ksq = kingSq(us ^ 1);
        if (fl == EP || fl == KSC || fl == QSC) { doMove(m); bool g = stk[sp].checkers != 0; undoMove(m); return g; }
        int pt = board[from] >> 1; if (fl & 8) pt = KNIGHT + (fl & 3);
        U64 o = (occ ^ bit(from)) | bit(to), k = bit(ksq);
        switch (pt) {
            case PAWN: if (pawnAtt[us][to] & k) return true; break;
            case KNIGHT: if (knightAtt[to] & k) return true; break;
            case BISHOP: if (bishopAtt(to, o) & k) return true; break;
            case ROOK: if (rookAtt(to, o) & k) return true; break;
            case QUEEN: if ((bishopAtt(to, o) | rookAtt(to, o)) & k) return true; break;
        }
        return (dc & bit(from)) && !(lineBB[from][to] & k);
    }
    bool seeGE(Move m, int thr) const {
        if (mflag(m) >= EP && mflag(m) != CAPTURE && (mflag(m) & 8 || mflag(m) == EP)) return 0 >= thr;
        if (mflag(m) == KSC || mflag(m) == QSC) return 0 >= thr;
        int from = mfrom(m), to = mto(m);
        int cap = board[to]; int swap = (cap == NOPC ? 0 : SEEV[cap >> 1]) - thr; if (swap < 0) return false;
        swap = SEEV[board[from] >> 1] - swap; if (swap <= 0) return true;
        U64 o = occ ^ bit(from) ^ bit(to); int s = board[from] & 1; U64 att = attackersTo(to, o), mine, b; int res = 1;
        while (true) {
            s ^= 1; att &= o; if (!(mine = att & col[s])) break;
            res ^= 1;
            if ((b = mine & pcs(PAWN))) { if ((swap = 100 - swap) < res) break; o ^= b & -b; att |= bishopAtt(to, o) & (pcs(BISHOP) | pcs(QUEEN)); }
            else if ((b = mine & pcs(KNIGHT))) { if ((swap = 320 - swap) < res) break; o ^= b & -b; }
            else if ((b = mine & pcs(BISHOP))) { if ((swap = 330 - swap) < res) break; o ^= b & -b; att |= bishopAtt(to, o) & (pcs(BISHOP) | pcs(QUEEN)); }
            else if ((b = mine & pcs(ROOK))) { if ((swap = 500 - swap) < res) break; o ^= b & -b; att |= rookAtt(to, o) & (pcs(ROOK) | pcs(QUEEN)); }
            else if ((b = mine & pcs(QUEEN))) { if ((swap = 900 - swap) < res) break; o ^= b & -b; att |= (bishopAtt(to, o) & (pcs(BISHOP) | pcs(QUEEN))) | (rookAtt(to, o) & (pcs(ROOK) | pcs(QUEEN))); }
            else return (att & ~col[s]) ? res ^ 1 : res;
        }
        return res;
    }

    bool insufficient() const {
        if (pcs(PAWN) | pcs(ROOK) | pcs(QUEEN)) return false;
        return popcnt(pcs(KNIGHT) | pcs(BISHOP)) <= 1;
    }
    bool repetition() const {
        const State &s = stk[sp]; int end = std::min(s.rule50, sp);
        for (int i = 4; i <= end; i += 2) if (stk[sp - i].key == s.key) return true;
        return false;
    }

    int gen(Move *ml, bool noisy) const {
        Move *p = ml; int us = stm, them = us ^ 1; U64 own = col[us], enemy = col[them], empty = ~occ, pawns = bb[PAWN * 2 + us];
        const State &s = stk[sp];
        U64 promoR = us == WHITE ? RANK_7 : RANK_2, thirdR = us == WHITE ? RANK_3 : RANK_6;
        int up = us == WHITE ? 8 : -8;
        auto sh = [&](U64 b) { return us == WHITE ? b << 8 : b >> 8; };
        U64 pp = pawns & promoR, np = pawns & ~promoR;
        if (!noisy) {
            U64 s1 = sh(np) & empty, s2 = sh(s1 & thirdR) & empty;
            while (s1) { int t = poplsb(s1); *p++ = mkMove(t - up, t, QUIET); }
            while (s2) { int t = poplsb(s2); *p++ = mkMove(t - 2 * up, t, DOUBLE); }
        }
        U64 pu = sh(pp) & empty;
        while (pu) { int t = poplsb(pu), f = t - up; *p++ = mkMove(f, t, 11); if (!noisy) { *p++ = mkMove(f, t, 10); *p++ = mkMove(f, t, 9); *p++ = mkMove(f, t, 8); } }
        for (int d = 0; d < 2; d++) {
            U64 att; int dl;
            if (us == WHITE) { att = d == 0 ? (pawns & ~FILE_A) << 7 : (pawns & ~FILE_H) << 9; dl = d == 0 ? 7 : 9; }
            else { att = d == 0 ? (pawns & ~FILE_A) >> 9 : (pawns & ~FILE_H) >> 7; dl = d == 0 ? -9 : -7; }
            att &= enemy;
            while (att) {
                int t = poplsb(att), f = t - dl;
                if (bit(f) & promoR) { *p++ = mkMove(f, t, 15); if (!noisy) { *p++ = mkMove(f, t, 14); *p++ = mkMove(f, t, 13); *p++ = mkMove(f, t, 12); } }
                else *p++ = mkMove(f, t, CAPTURE);
            }
        }
        if (s.ep >= 0) { U64 a = pawnAtt[them][s.ep] & pawns; while (a) *p++ = mkMove(poplsb(a), s.ep, EP); }
        U64 target = noisy ? enemy : ~own;
        for (int t = KNIGHT; t <= KING; t++) {
            U64 pc = bb[t * 2 + us];
            while (pc) {
                int f = poplsb(pc); U64 a;
                switch (t) { case KNIGHT: a = knightAtt[f]; break; case BISHOP: a = bishopAtt(f, occ); break; case ROOK: a = rookAtt(f, occ); break;
                             case QUEEN: a = bishopAtt(f, occ) | rookAtt(f, occ); break; default: a = kingAtt[f]; }
                a &= target;
                while (a) { int to = poplsb(a); *p++ = mkMove(f, to, (bit(to) & enemy) ? CAPTURE : QUIET); }
            }
        }
        if (!noisy && !s.checkers && s.castle) {
            if (us == WHITE) {
                if ((s.castle & 1) && !(occ & (bit(5) | bit(6))) && !attacked(5, BLACK) && !attacked(6, BLACK)) *p++ = mkMove(4, 6, KSC);
                if ((s.castle & 2) && !(occ & (bit(1) | bit(2) | bit(3))) && !attacked(3, BLACK) && !attacked(2, BLACK)) *p++ = mkMove(4, 2, QSC);
            } else {
                if ((s.castle & 4) && !(occ & (bit(61) | bit(62))) && !attacked(61, WHITE) && !attacked(62, WHITE)) *p++ = mkMove(60, 62, KSC);
                if ((s.castle & 8) && !(occ & (bit(57) | bit(58) | bit(59))) && !attacked(59, WHITE) && !attacked(58, WHITE)) *p++ = mkMove(60, 58, QSC);
            }
        }
        return (int)(p - ml);
    }

    // ---- setup from the PX ABI (a8 = 0) --------------------------------------
    void setABI(const int32_t *a) {
        clear();
        for (int i = 0; i < 64; i++) {
            int v = a[i]; if (!v) continue; int c = (v & 8) ? 1 : 0, t = (v & 7) - 1; rawAdd(mk(t, c), i ^ 56);
        }
        stm = a[64] ? 1 : 0; int c = a[65]; int ep = a[66] >= 0 ? (a[66] ^ 56) : -1;
        finalize(c, ep, a[67] < 0 ? 0 : a[67]);
    }
#ifndef __wasm__
    bool setFen(const std::string &fen) {
        clear(); std::istringstream is(fen); std::string b, t, c, e; int hm = 0, fm = 1;
        if (!(is >> b >> t >> c >> e)) return false; is >> hm >> fm;
        int r = 7, f = 0;
        for (char ch : b) {
            if (ch == '/') { r--; f = 0; } else if (ch >= '1' && ch <= '8') f += ch - '0';
            else { const char *k = "pnbrqk"; int col_ = (ch >= 'a') ? 1 : 0; char lc = (char)tolower(ch); const char *q = strchr(k, lc); if (!q) return false; rawAdd(mk((int)(q - k), col_), r * 8 + f); f++; }
        }
        stm = t == "b"; int cs = 0; for (char ch : c) { if (ch == 'K') cs |= 1; if (ch == 'Q') cs |= 2; if (ch == 'k') cs |= 4; if (ch == 'q') cs |= 8; }
        int ep = e == "-" ? -1 : (e[0] - 'a') + (e[1] - '1') * 8;
        finalize(cs, ep, hm); return true;
    }
#endif
};

// ---------------------------------------------------------------- evaluation
struct PawnEntry { U64 key; int mg, eg; U64 passed[2], att[2]; };
constexpr int PAWN_N = 1 << 14;
static PawnEntry pawnTT[PAWN_N];
int gKingMul[2] = {100, 100}, gThreat = 100, gMob = 100;

static const int connMg[8] = {0, 0, 6, 8, 12, 22, 36, 0}, connEg[8] = {0, 0, 4, 8, 14, 28, 50, 0};
static const int passMg[8] = {0, 2, 6, 14, 30, 58, 98, 0}, passEg[8] = {0, 6, 14, 30, 58, 100, 160, 0};

static void computePawns(const Position &p, PawnEntry &pe) {
    pe.key = p.st().pawnKey; pe.mg = pe.eg = 0; pe.passed[0] = pe.passed[1] = 0;
    for (int c = 0; c < 2; c++) {
        int them = c ^ 1, sg = c ? -1 : 1; U64 own = p.pcs(PAWN, c), en = p.pcs(PAWN, them), ps = own;
        pe.att[c] = c == WHITE ? (((own & ~FILE_A) << 7) | ((own & ~FILE_H) << 9)) : (((own & ~FILE_A) >> 9) | ((own & ~FILE_H) >> 7));
        int mg = 0, eg = 0;
        while (ps) {
            int s = poplsb(ps), f = s & 7, r = s >> 3, rr = c ? 7 - r : r;
            bool doubled = own & fwdFile[c][s], iso = !(own & adjFiles[f]);
            bool pass = !(en & passedMask[c][s]) && !doubled;
            if (doubled) { mg -= 9; eg -= 18; }
            if (iso) { mg -= 10; eg -= 15; }
            else if (!(own & passedMask[them][s] & adjFiles[f]) && !(pawnAtt[them][s] & own)) {  // backward-ish: no support, stop square attacked
                int stop = s + (c ? -8 : 8); if (pawnAtt[c][stop] & en) { mg -= 8; eg -= 10; }
            }
            if (pass) pe.passed[c] |= bit(s);
            if (pawnAtt[them][s] & own) { mg += connMg[rr]; eg += connEg[rr]; }
            else if (own & ((bit(s) << 1 & ~FILE_A) | (bit(s) >> 1 & ~FILE_H))) { mg += connMg[rr] / 2; eg += connEg[rr] / 2; }
        }
        pe.mg += sg * mg; pe.eg += sg * eg;
    }
}

static AI int dist(int a, int b) { return std::max(std::abs((a & 7) - (b & 7)), std::abs((a >> 3) - (b >> 3))); }

int evaluate(const Position &p) {
    const State &s = p.st();
    int mg = s.mg, eg = s.eg, phase = std::min(s.phase, 24);
    PawnEntry &pe = pawnTT[s.pawnKey & (PAWN_N - 1)];
    if (pe.key != s.pawnKey) computePawns(p, pe);
    mg += pe.mg; eg += pe.eg;
    U64 occ = p.occ, attBy[2][6] = {}, allAtt[2];
    int units[2] = {0, 0}, cnt[2] = {0, 0}; bool qAtk[2] = {false, false};
    U64 kz[2];
    for (int c = 0; c < 2; c++) { int k = p.kingSq(c); kz[c] = kingAtt[k] | bit(k) | (c ? kingAtt[k] >> 8 : kingAtt[k] << 8); }
    for (int c = 0; c < 2; c++) {
        int them = c ^ 1, sg = c ? -1 : 1, mg0 = 0, eg0 = 0;
        U64 mob = ~(p.pcs(PAWN, c) | p.pcs(KING, c) | pe.att[them]), ownP = p.pcs(PAWN, c), enP = p.pcs(PAWN, them);
        int eks = p.kingSq(them);
        for (int t = KNIGHT; t <= QUEEN; t++) {
            U64 b = p.pcs(t, c);
            if (t == BISHOP && popcnt(b) >= 2) { mg0 += 30; eg0 += 50; }
            while (b) {
                int q = poplsb(b); U64 a;
                if (t == KNIGHT) a = knightAtt[q]; else if (t == BISHOP) a = bishopAtt(q, occ & ~p.pcs(QUEEN, c));
                else if (t == ROOK) a = rookAtt(q, occ & ~(p.pcs(ROOK, c) | p.pcs(QUEEN, c))); else a = bishopAtt(q, occ) | rookAtt(q, occ);
                attBy[c][t] |= a; int m = popcnt(a & mob);
                switch (t) {
                    case KNIGHT: mg0 += (m - 4) * 4 * gMob / 100; eg0 += (m - 4) * 4 * gMob / 100; break;
                    case BISHOP: mg0 += (m - 6) * 5 * gMob / 100; eg0 += (m - 6) * 5 * gMob / 100; break;
                    case ROOK: mg0 += (m - 7) * 2 * gMob / 100; eg0 += (m - 7) * 4 * gMob / 100; break;
                    default: mg0 += (m - 13) * gMob / 100; eg0 += (m - 13) * 2 * gMob / 100;
                }
                int rr = c ? 7 - (q >> 3) : (q >> 3);
                if ((t == KNIGHT || t == BISHOP) && rr >= 3 && rr <= 5 && (pawnAtt[them][q] & ownP) && !(passedMask[c][q] & adjFiles[q & 7] & enP)) { mg0 += t == KNIGHT ? 24 : 12; eg0 += t == KNIGHT ? 14 : 8; }
                if (t == ROOK) {
                    U64 fb = FILE_A << (q & 7);
                    if (!(fb & ownP)) { if (!(fb & enP)) { mg0 += 20; eg0 += 10; } else { mg0 += 10; eg0 += 5; } }
                    if (rr == 6 && ((eks >> 3) == (c ? 0 : 7) || (enP & (RANK_1 << (8 * (c ? 1 : 6)))))) { mg0 += 15; eg0 += 25; }
                }
                U64 z = a & kz[them];
                if (z) { static const int w[6] = {0, 2, 2, 3, 5, 0}; units[them] += w[t] * popcnt(z); cnt[them]++; if (t == QUEEN) qAtk[them] = true; }
            }
        }
        attBy[c][PAWN] = pe.att[c]; attBy[c][KING] = kingAtt[p.kingSq(c)];
        allAtt[c] = attBy[c][0] | attBy[c][1] | attBy[c][2] | attBy[c][3] | attBy[c][4] | attBy[c][5];
        // passed pawns
        U64 ps = pe.passed[c];
        while (ps) {
            int q = poplsb(ps), rr = c ? 7 - (q >> 3) : (q >> 3), stop = q + (c ? -8 : 8);
            int bm = passMg[rr], be = passEg[rr];
            if (rr >= 2) be += (dist(eks, stop) * 5 - dist(p.kingSq(c), stop) * 2) * rr / 2;
            if (occ & bit(stop)) { if (p.col[them] & bit(stop)) { bm /= 2; be = be * 2 / 3; } }
            else if (allAtt[them] & bit(stop)) { bm = bm * 3 / 4; be = be * 4 / 5; }
            mg0 += bm; eg0 += be;
        }
        mg += sg * mg0; eg += sg * eg0;
    }
    for (int c = 0; c < 2; c++) {  // threats + king safety (computed on side c)
        int them = c ^ 1, sg = c ? -1 : 1, mg0 = 0, eg0 = 0;
        U64 minors = p.pcs(KNIGHT, them) | p.pcs(BISHOP, them), rq = p.pcs(ROOK, them) | p.pcs(QUEEN, them);
        mg0 += (popcnt(attBy[c][PAWN] & (minors | rq)) * 35) * gThreat / 100; eg0 += (popcnt(attBy[c][PAWN] & (minors | rq)) * 22) * gThreat / 100;
        mg0 += popcnt((attBy[c][KNIGHT] | attBy[c][BISHOP]) & rq) * 22 * gThreat / 100; eg0 += popcnt((attBy[c][KNIGHT] | attBy[c][BISHOP]) & rq) * 18 * gThreat / 100;
        mg0 += popcnt(attBy[c][ROOK] & p.pcs(QUEEN, them)) * 18; eg0 += popcnt(attBy[c][ROOK] & p.pcs(QUEEN, them)) * 12;
        U64 hang = (minors | rq) & allAtt[c] & ~allAtt[them]; mg0 += popcnt(hang) * 10 * gThreat / 100; eg0 += popcnt(hang) * 8 * gThreat / 100;
        mg += sg * mg0; eg += sg * eg0;
    }
    for (int c = 0; c < 2; c++) {  // king safety of colour c
        int sg = c ? -1 : 1, k = p.kingSq(c), f = std::min(6, std::max(1, k & 7)); U64 own = p.pcs(PAWN, c), en = p.pcs(PAWN, c ^ 1);
        int sh = 0;
        for (int ff = f - 1; ff <= f + 1; ff++) {
            U64 ahead = own & fwdFile[c][(k & ~7) + ff];
            if (ahead) { int q = c ? 63 - __builtin_clzll(ahead) : lsb(ahead); int d = std::abs((q >> 3) - (k >> 3)); sh += d == 1 ? 12 : d == 2 ? 8 : 3; }
            else sh -= !((FILE_A << ff) & en) ? 22 : 14;
        }
        int pen = 0;
        if (cnt[c] >= 2 || (cnt[c] >= 1 && qAtk[c])) { int u = units[c]; if (!qAtk[c]) u = u * 6 / 10; pen = std::min(500, u * u / 8) * gKingMul[c] / 100; }
        mg += sg * (sh - pen); eg += sg * (-pen / 6);
    }
    // endgame scaling
    int scale = 64; {
        int strong = eg > 0 ? 0 : 1, weak = strong ^ 1;
        auto npm = [&](int c) { return popcnt(p.pcs(KNIGHT, c)) * 320 + popcnt(p.pcs(BISHOP, c)) * 330 + popcnt(p.pcs(ROOK, c)) * 500 + popcnt(p.pcs(QUEEN, c)) * 900; };
        int ns = npm(strong), nw = npm(weak);
        if (!p.pcs(PAWN, strong)) scale = (ns - nw <= 340) ? (ns <= 340 ? 0 : 10) : 64;
        else if (ns == 330 && nw == 330 && popcnt(p.pcs(BISHOP)) == 2) {   // opposite-coloured bishops
            const U64 DARK = 0xAA55AA55AA55AA55ULL; U64 B = p.pcs(BISHOP);
            if ((B & DARK) && (B & ~DARK)) scale = 44;
        }
    }
    int sc = (mg * phase + (eg * scale / 64) * (24 - phase)) / 24 + 12 * (p.stm ? -1 : 1);
    return p.stm ? -sc : sc;
}

// ---------------------------------------------------------------- transposition table
constexpr int INF = 32000, MATE = 30000, MATE_BOUND = MATE - 256, NONE = 32001, MAXPLY = 128;
enum { B_NONE = 0, B_UPPER = 1, B_LOWER = 2, B_EXACT = 3 };
struct TTEntry { U64 key; Move move; int16_t score, eval; uint8_t depth, gb; };
struct alignas(64) TTBucket { TTEntry e[4]; };
struct TT {
    TTBucket *tab = nullptr; U64 mask = 0; uint8_t gen = 0;
#ifdef __wasm__
    void resize(int) { static TTBucket st[(PX_TT_MB * 1024 * 1024) / 64]; tab = st; mask = sizeof(st) / 64 - 1; }
#else
    void resize(int mb) {
        U64 n = 1; while (n * 2 * 64 <= (U64)mb * 1024 * 1024) n *= 2;
        std::free(tab); tab = (TTBucket *)std::aligned_alloc(64, n * 64); mask = n - 1; clear();
    }
#endif
    void clear() { std::memset(tab, 0, (mask + 1) * 64); gen = 0; }
    TTEntry *probe(U64 key, bool &hit) {
        TTBucket &b = tab[key & mask];
        for (int i = 0; i < 4; i++) if (b.e[i].key == key && b.e[i].gb) { hit = true; return &b.e[i]; }
        hit = false; TTEntry *r = &b.e[0]; int rs = 1 << 30;
        for (int i = 0; i < 4; i++) { int v = b.e[i].depth - 8 * (((gen - (b.e[i].gb >> 2)) & 63)); if (!b.e[i].gb) v = -1 << 20; if (v < rs) { rs = v; r = &b.e[i]; } }
        return r;
    }
    void store(TTEntry *e, U64 key, Move m, int score, int ev, int depth, int bound, bool hit) {
        if (m || e->key != key) e->move = m;
        if (!hit || bound == B_EXACT || depth + 4 > e->depth || (((gen - (e->gb >> 2)) & 63) != 0)) {
            e->key = key; e->score = (int16_t)score; e->eval = (int16_t)ev; e->depth = (uint8_t)std::max(0, depth); e->gb = (uint8_t)((gen << 2) | bound);
        }
    }
};
AI int toTT(int s, int ply) { return s >= MATE_BOUND ? s + ply : s <= -MATE_BOUND ? s - ply : s; }
AI int fromTT(int s, int ply) { return s >= MATE_BOUND ? s - ply : s <= -MATE_BOUND ? s + ply : s; }

// ---------------------------------------------------------------- search
struct SS { int ply; Move move; int pc; int eval; Move killers[2]; Move excluded; int16_t *ch; };
struct Limits { double soft = 1e18, hard = 1e18; int maxDepth = 64; U64 maxNodes = ~0ULL; int qLimit = -1; };

struct Engine {
    Position pos; TT tt; Limits lim;
    SS ssArr[MAXPLY + 8]; Move pv[MAXPLY + 2][MAXPLY + 2]; int pvLen[MAXPLY + 2];
    int16_t mainH[2][64][64]; int16_t capH[12][64][6]; Move counter[12][64]; static int16_t contH[12][64][768];
    U64 nodes = 0; bool stop = false; double t0 = 0; int seldepth = 0; bool printInfo = false; int rootDepth = 0;
    Move partialMove = 0;

    void clearHistory() { std::memset(mainH, 0, sizeof mainH); std::memset(capH, 0, sizeof capH); std::memset(counter, 0, sizeof counter); std::memset(contH, 0, sizeof(int16_t) * 12 * 64 * 768); }
    AI static void upd(int16_t &h, int b) { h += b - h * std::abs(b) / 16384; }
    AI void checkTime() { if (nowMs() - t0 >= lim.hard || nodes >= lim.maxNodes) stop = true; }

    void scoreMoves(MoveList &ml, Move ttm, SS *ss) {
        int us = pos.stm; Move k1 = ss->killers[0], k2 = ss->killers[1], cm = 0;
        int16_t *c1 = (ss - 1)->ch, *c2 = (ss - 2)->ch;
        if (c1 && (ss - 1)->move && (ss - 1)->move != NULLMV) cm = counter[(ss - 1)->pc][mto((ss - 1)->move)];
        for (int i = 0; i < ml.n; i++) {
            Move m = ml.mv[i]; int f = mfrom(m), t = mto(m), fl = mflag(m), pc = pos.board[f];
            if (m == ttm) { ml.sc[i] = 1 << 30; continue; }
            if (isNoisy(m)) {
                int cap = fl == EP ? PAWN : (fl & 4) ? (pos.board[t] >> 1) : 0, v = 0;
                if (fl & 8) v += SEEV[KNIGHT + (fl & 3)] - 100;
                if (fl & 4) v += SEEV[cap] * 8 - (pc >> 1) * 10 + capH[pc][t][cap] / 16;
                bool good = (fl & 8) ? ((fl & 3) == 3) : pos.seeGE(m, 0);
                ml.sc[i] = good ? 1000000 + v : -1000000 + v;
            } else if (m == k1) ml.sc[i] = 900000; else if (m == k2) ml.sc[i] = 800000; else if (m == cm) ml.sc[i] = 700000;
            else {
                int v = mainH[us][f][t]; int idx = pc * 64 + t; if (c1) v += c1[idx]; if (c2) v += c2[idx]; ml.sc[i] = v;
            }
        }
    }
    AI Move pick(MoveList &ml, int i) {
        int b = i; for (int j = i + 1; j < ml.n; j++) if (ml.sc[j] > ml.sc[b]) b = j;
        std::swap(ml.mv[i], ml.mv[b]); std::swap(ml.sc[i], ml.sc[b]); return ml.mv[i];
    }

    template <bool PV> int qsearch(int alpha, int beta, int qply, SS *ss) {
        int ply = ss->ply; if (PV) pvLen[ply] = ply;
        if (stop) return 0;
        if ((++nodes & 2047) == 0) checkTime();
        if (ply > seldepth) seldepth = ply;
        bool inCheck = pos.checkers() != 0;
        if (pos.st().rule50 >= 100 || pos.repetition() || pos.insufficient()) return 0;
        if (ply >= MAXPLY - 1) return inCheck ? 0 : evaluate(pos);
        U64 key = pos.st().key; bool hit; TTEntry *e = tt.probe(key, hit);
        int ttScore = NONE, ttb = 0; Move ttm = 0;
        if (hit) { ttm = e->move; ttb = e->gb & 3; if (e->score != NONE) ttScore = fromTT(e->score, ply); }
        if (!PV && hit && ttScore != NONE && (ttb == B_EXACT || (ttb == B_LOWER && ttScore >= beta) || (ttb == B_UPPER && ttScore <= alpha))) return ttScore;
        int best, stand = -INF, ev = NONE;
        if (!inCheck) {
            ev = (hit && e->eval != NONE) ? e->eval : evaluate(pos); stand = ev;
            if (hit && ttScore != NONE && ((ttb == B_LOWER && ttScore > stand) || (ttb == B_UPPER && ttScore < stand) || ttb == B_EXACT)) stand = ttScore;
            if (stand >= beta) { if (!hit) tt.store(e, key, 0, toTT(stand, ply), ev, 0, B_LOWER, false); return stand; }
            if (lim.qLimit >= 0 && qply >= lim.qLimit) return stand;
            if (PV && stand > alpha) alpha = stand;
        }
        best = stand; int oa = alpha; Move bestMove = 0;
        MoveList ml; ml.n = pos.gen(ml.mv, !inCheck); scoreMoves(ml, ttm, ss);
        int legalCount = 0;
        for (int i = 0; i < ml.n; i++) {
            Move m = pick(ml, i); if (!pos.legal(m)) continue; legalCount++;
            if (!inCheck) {
                int fl = mflag(m), cap = fl == EP ? PAWN : (fl & 4) ? pos.board[mto(m)] >> 1 : 0;
                if (!(fl & 8) && stand + SEEV[cap] + 140 < alpha) continue;
                if (!pos.seeGE(m, 0)) continue;
            } else if (best > -MATE_BOUND && ml.sc[i] < -500000 && legalCount > 1) continue;
            SS *n = ss + 1; ss->move = m; ss->pc = pos.board[mfrom(m)]; ss->ch = &contH[ss->pc][mto(m)][0];
            pos.doMove(m); int v = -qsearch<PV>(-beta, -alpha, qply + 1, n); pos.undoMove(m);
            if (stop) return 0;
            if (v > best) { best = v; bestMove = m; if (v > alpha) { if (PV) { pv[ply][ply] = m; for (int j = ply + 1; j < pvLen[ply + 1]; j++) pv[ply][j] = pv[ply + 1][j]; pvLen[ply] = pvLen[ply + 1]; } if (v >= beta) break; alpha = v; } }
        }
        if (inCheck && !legalCount) return -MATE + ply;
        tt.store(e, key, bestMove, toTT(best, ply), ev, 0, best >= beta ? B_LOWER : (PV && best > oa) ? B_EXACT : B_UPPER, hit);
        return best;
    }

    void updateStats(Move best, Move *quiets, int nq, Move *caps, int nc, int depth, SS *ss) {
        int bonus = std::min(2000, 16 * depth * depth + 32 * depth), us = pos.stm;
        int16_t *c1 = (ss - 1)->ch, *c2 = (ss - 2)->ch;
        if (!isNoisy(best)) {
            if (ss->killers[0] != best) { ss->killers[1] = ss->killers[0]; ss->killers[0] = best; }
            if (c1 && (ss - 1)->move && (ss - 1)->move != NULLMV) counter[(ss - 1)->pc][mto((ss - 1)->move)] = best;
            auto bump = [&](Move m, int b) {
                int f = mfrom(m), t = mto(m), idx = pos.board[f] * 64 + t; upd(mainH[us][f][t], b); if (c1) upd(c1[idx], b); if (c2) upd(c2[idx], b);
            };
            bump(best, bonus); for (int i = 0; i < nq; i++) if (quiets[i] != best) bump(quiets[i], -bonus);
        } else {
            int pc = pos.board[mfrom(best)], cap = mflag(best) == EP ? PAWN : (mflag(best) & 4) ? pos.board[mto(best)] >> 1 : 0; upd(capH[pc][mto(best)][cap], bonus);
        }
        for (int i = 0; i < nc; i++) if (caps[i] != best) {
            Move m = caps[i]; int pc = pos.board[mfrom(m)], cap = mflag(m) == EP ? PAWN : (mflag(m) & 4) ? pos.board[mto(m)] >> 1 : 0; upd(capH[pc][mto(m)][cap], -bonus);
        }
    }

    template <bool PV> int search(int alpha, int beta, int depth, SS *ss, bool cutNode) {
        const int ply = ss->ply; const bool root = ply == 0; const int us = pos.stm;
        if (PV) pvLen[ply] = ply;
        if (stop) return 0;
        if ((++nodes & 2047) == 0) checkTime();
        if (stop) return 0;
        if (ply > seldepth) seldepth = ply;
        const bool inCheck = pos.checkers() != 0;
        if (!root) {
            if (pos.st().rule50 >= 100 || pos.repetition() || pos.insufficient()) return 0;
            if (ply >= MAXPLY - 1) return inCheck ? 0 : evaluate(pos);
            alpha = std::max(alpha, -MATE + ply); beta = std::min(beta, MATE - ply - 1); if (alpha >= beta) return alpha;
        }
        if (depth <= 0) return qsearch<PV>(alpha, beta, 0, ss);
        Move excluded = ss->excluded;
        U64 key = pos.st().key ^ (excluded ? ((U64)excluded * 0x9E3779B97F4A7C15ULL) : 0);
        bool hit; TTEntry *e = tt.probe(key, hit);
        Move ttm = hit ? e->move : 0; int ttScore = (hit && e->score != NONE) ? fromTT(e->score, ply) : NONE, ttb = hit ? (e->gb & 3) : 0, ttd = hit ? e->depth : 0;
        if (root && !ttm) ttm = 0;
        if (!PV && !excluded && hit && ttd >= depth && ttScore != NONE && pos.st().rule50 < 90 &&
            (ttb == B_EXACT || (ttb == B_LOWER && ttScore >= beta) || (ttb == B_UPPER && ttScore <= alpha))) return ttScore;
        int eval = NONE; bool improving = false;
        if (inCheck) ss->eval = NONE;
        else {
            eval = (hit && e->eval != NONE) ? e->eval : evaluate(pos); ss->eval = eval;
            if (hit && ttScore != NONE && ((ttb == B_LOWER && ttScore > eval) || (ttb == B_UPPER && ttScore < eval) || ttb == B_EXACT)) eval = ttScore;
            improving = ply >= 2 && (ss - 2)->eval != NONE && ss->eval > (ss - 2)->eval;
        }
        (ss + 2)->killers[0] = (ss + 2)->killers[1] = 0;
        if (!PV && !inCheck && !excluded) {
            if (depth <= 3 && eval + 200 + 150 * depth <= alpha) { int v = qsearch<false>(alpha, alpha + 1, 0, ss); if (v <= alpha) return v; }
            if (depth <= 8 && eval - (85 * depth - 45 * improving) >= beta && eval < MATE_BOUND && beta > -MATE_BOUND) return (eval + beta) / 2;
            if (depth >= 3 && eval >= beta && ss->eval >= beta && (ss - 1)->move != NULLMV && pos.hasNonPawn(us) && beta > -MATE_BOUND) {
                int R = 3 + depth / 4 + std::min((eval - beta) / 180, 3);
                ss->move = NULLMV; ss->ch = nullptr; pos.doNull();
                int v = -search<false>(-beta, -beta + 1, depth - R, ss + 1, !cutNode);
                pos.undoNull(); if (stop) return 0;
                if (v >= beta) return v >= MATE_BOUND ? beta : v;
            }
        }
        if (depth >= 4 && !ttm && (PV || cutNode)) depth--;
        MoveList ml; ml.n = pos.gen(ml.mv, false); scoreMoves(ml, ttm, ss);
        U64 dc = pos.blockers(us ^ 1, us);
        int best = -INF, oa = alpha, mc = 0, nq = 0, nc = 0; Move bestMove = 0, quiets[64], caps[32]; bool skipQ = false;
        for (int i = 0; i < ml.n; i++) {
            Move m = pick(ml, i); if (m == excluded || !pos.legal(m)) continue;
            mc++; bool noisy = isNoisy(m); bool gc = pos.givesCheck(m, dc);
            int pc = pos.board[mfrom(m)], to = mto(m);
            int hist = noisy ? 0 : mainH[us][mfrom(m)][to] + ((ss - 1)->ch ? (ss - 1)->ch[pc * 64 + to] : 0);
            int lmrD = std::max(0, depth - 1 - lmrT[std::min(depth, 63)][std::min(mc, 63)]);
            if (!root && best > -MATE_BOUND && pos.hasNonPawn(us)) {
                if (!noisy) {
                    if (skipQ) continue;
                    if (mc >= (3 + depth * depth) / (2 - improving)) { skipQ = true; continue; }
                    if (!gc && !inCheck && lmrD < 7 && ss->eval + 120 + 100 * lmrD <= alpha) { skipQ = true; continue; }
                    if (lmrD < 4 && hist < -3000 * depth) continue;
                    if (!pos.seeGE(m, -20 * lmrD * lmrD)) continue;
                } else if (!gc && depth <= 6 && !pos.seeGE(m, -90 * depth)) continue;
            }
            int ext = 0;
            if (!root && depth >= 8 && m == ttm && !excluded && ttScore != NONE && std::abs(ttScore) < MATE_BOUND && (ttb & B_LOWER) && ttd >= depth - 3) {
                int sb = ttScore - 2 * depth; ss->excluded = m;
                int v = search<false>(sb - 1, sb, (depth - 1) / 2, ss, cutNode); ss->excluded = 0;
                if (stop) return 0;
                if (v < sb) ext = (!PV && v < sb - 30) ? 2 : 1; else if (sb >= beta) return sb; else if (ttScore >= beta) ext = -1;
            } else if (gc && !root && ply < 2 * rootDepth + 8 && pos.seeGE(m, 0)) ext = 1;
            int nd = depth - 1 + ext;
            ss->move = m; ss->pc = pc; ss->ch = &contH[pc][to][0];
            pos.doMove(m); int v;
            if (depth >= 3 && mc > 1 + root && (!noisy || ml.sc[i] < 0)) {
                int r = lmrT[std::min(depth, 63)][std::min(mc, 63)] + !improving - PV + cutNode - gc - inCheck;
                if (!noisy) { r -= std::max(-2, std::min(2, hist / 6000)); if (m == ss->killers[0] || m == ss->killers[1]) r--; }
                r = std::max(0, std::min(r, nd - 1)); int d = nd - r;
                v = -search<false>(-alpha - 1, -alpha, d, ss + 1, true);
                if (v > alpha && d < nd) v = -search<false>(-alpha - 1, -alpha, nd, ss + 1, !cutNode);
            } else if (!PV || mc > 1) v = -search<false>(-alpha - 1, -alpha, nd, ss + 1, !cutNode);
            else v = alpha + 1;
            if (PV && (mc == 1 || v > alpha)) v = -search<true>(-beta, -alpha, nd, ss + 1, false);
            pos.undoMove(m);
            if (stop) return 0;
            if (v > best) {
                best = v;
                if (v > alpha) {
                    bestMove = m; if (root) partialMove = m;
                    if (PV) { pv[ply][ply] = m; for (int j = ply + 1; j < pvLen[ply + 1]; j++) pv[ply][j] = pv[ply + 1][j]; pvLen[ply] = pvLen[ply + 1]; }
                    if (v >= beta) break;
                    alpha = v;
                }
            }
            if (m != bestMove) { if (noisy) { if (nc < 32) caps[nc++] = m; } else if (nq < 64) quiets[nq++] = m; }
        }
        if (!mc) return excluded ? alpha : inCheck ? -MATE + ply : 0;
        if (best >= beta) updateStats(bestMove, quiets, nq, caps, nc, depth, ss);
        if (!excluded) tt.store(e, key, bestMove, toTT(best, ply), ss->eval, depth, best >= beta ? B_LOWER : (PV && best > oa) ? B_EXACT : B_UPPER, hit);
        return best;
    }

    // ---- iterative deepening ---------------------------------------------------
    struct Result { Move move = 0; int score = 0, depth = 0; };
    Result think(const Limits &L, const U64 *) {
        lim = L; stop = false; nodes = 0; seldepth = 0; t0 = nowMs(); tt.gen = (tt.gen + 1) & 63; partialMove = 0;
        std::memset(ssArr, 0, sizeof ssArr); for (int i = 0; i < MAXPLY + 8; i++) ssArr[i].ply = i - 4;
        SS *ss = &ssArr[4];
        Result res; MoveList root; root.n = pos.gen(root.mv, false); int nl = 0; Move only = 0;
        for (int i = 0; i < root.n; i++) if (pos.legal(root.mv[i])) { nl++; if (!only) only = root.mv[i]; }
        if (!nl) return res;
        res.move = only; int prev = 0; Move lastBest = 0; int stab = 0;
        for (int d = 1; d <= lim.maxDepth; d++) {
            rootDepth = d; partialMove = 0; int delta = 14, alpha = -INF, beta = INF, v;
            if (d >= 5) { alpha = std::max(-INF, prev - delta); beta = std::min(INF, prev + delta); }
            while (true) {
                v = search<true>(alpha, beta, d, ss, false);
                if (stop) break;
                if (v <= alpha) { beta = (alpha + beta) / 2; alpha = std::max(-INF, v - delta); }
                else if (v >= beta) beta = std::min(INF, v + delta);
                else break;
                delta += delta / 2 + 4; if (delta > 800) { alpha = -INF; beta = INF; }
            }
            if (stop) { if (partialMove && d > 1) res.move = partialMove; break; }
            res.move = pv[0][0] ? pv[0][0] : res.move; res.score = v; res.depth = d; prev = v;
#ifndef __wasm__
            if (printInfo) {
                double el = nowMs() - t0; std::printf("info depth %d seldepth %d score ", d, seldepth);
                if (std::abs(v) >= MATE_BOUND) std::printf("mate %d", (v > 0 ? (MATE - v + 1) / 2 : -(MATE + v + 1) / 2)); else std::printf("cp %d", v);
                std::printf(" nodes %llu nps %llu time %d pv", (unsigned long long)nodes, (unsigned long long)(nodes / (el / 1000 + 1e-9)), (int)el);
                for (int j = 0; j < pvLen[0]; j++) std::printf(" %c%c%c%c%s", 'a' + (mfrom(pv[0][j]) & 7), '1' + (mfrom(pv[0][j]) >> 3), 'a' + (mto(pv[0][j]) & 7), '1' + (mto(pv[0][j]) >> 3),
                    (mflag(pv[0][j]) & 8) ? (const char *[]){"n", "b", "r", "q"}[mflag(pv[0][j]) & 3] : "");
                std::printf("\n"); std::fflush(stdout);
            }
#endif
            double el = nowMs() - t0;
            if (res.move == lastBest) stab++; else { stab = 0; lastBest = res.move; }
            double f = 1.0; if (d >= 6) { if (stab == 0) f = 1.5; else if (stab >= 4) f = 0.7; }
            if (nl == 1 && d >= 8) break;
            if (el > lim.soft * f) break;
            if (std::abs(v) >= MATE_BOUND && MATE - std::abs(v) < d - 2) break;
        }
        return res;
    }
};
int16_t Engine::contH[12][64][768];

static Engine *G = nullptr;
static Engine &eng() { if (!G) { initTables(); G = (Engine *)std::calloc(1, sizeof(Engine)); G->tt.resize(PX_TT_MB); } return *G; }

U64 perft(Position &p, int d) {
    Move ml[256]; int n = p.gen(ml, false); U64 t = 0;
    for (int i = 0; i < n; i++) { if (!p.legal(ml[i])) continue; if (d == 1) { t++; continue; } p.doMove(ml[i]); t += perft(p, d - 1); p.undoMove(ml[i]); }
    return t;
}

}  // namespace px

// =============================================================================
//  PX ABI (identical to PX 3, so the game can load PX 4 in place of PX 3)
//  io[0..63] board (a8=0; 1..6 = P N B R Q K, +8 black)   io[64] turn(1=black)
//  io[65] castling bits (WK1 WQ2 BK4 BQ8)  io[66] ep square or -1  io[67] halfmove  io[68] fullmove
//  io[69] mode(0 random,1 skill-limited,2 full) io[70] ms io[71] depth io[72] qd io[73] T*1000
//  io[74] oops*1000 io[75] mate*1000 io[76] style io[77] seed io[78] nReps ; reps at io[100+67*i]
//  result: io[0]=from io[1]=to io[2]=promo(2..5=N,B,R,Q) io[3]=score io[4]=depth io[5]=nodes io[6]=1 ok / 0 none
// =============================================================================
static int32_t PX_IO[8192];
using namespace px;

extern "C" {
#ifdef __wasm__
__attribute__((export_name("px_init")))
#endif
void px_init(void) { eng(); }
#ifdef __wasm__
__attribute__((export_name("px_io")))
#endif
int32_t *px_io(void) { return PX_IO; }
#ifdef __wasm__
__attribute__((export_name("px_perft")))
#endif
int px_perft(int depth) { eng(); Position p; p.setABI(PX_IO); return (int)perft(p, depth); }

#ifdef __wasm__
__attribute__((export_name("px_search")))
#endif
void px_search(void) {
    Engine &E = eng(); int32_t *io = PX_IO;
    int mode = io[69], ms = io[70], depth = io[71], qd = io[72], T = io[73], oops = io[74], mateP = io[75], style = io[76], nrep = io[78];
    uint32_t seed = (uint32_t)io[77] * 2654435761u + 12345u;
    auto rnd = [&]() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return (seed & 0xFFFFFF) / 16777216.0; };
    Position &P = E.pos;
    // history of earlier positions (for repetition detection)
    int n = std::max(0, std::min(nrep, 100));
    static int32_t tmp[67]; Position hp; U64 keys[100];
    for (int i = 0; i < n; i++) { std::memcpy(tmp, io + 100 + i * 67, sizeof tmp); int32_t a[69] = {0}; std::memcpy(a, tmp, 67 * sizeof(int32_t)); hp.setABI(a); keys[i] = hp.st().key; }
    P.setABI(io);
    State root = P.stk[0]; P.sp = n; P.stk[n] = root;
    for (int i = 0; i < n; i++) { P.stk[i] = root; P.stk[i].key = keys[i]; }
    // style
    gKingMul[0] = gKingMul[1] = 100; gThreat = 100; gMob = 100; int us = P.stm;
    if (style == 1) { gKingMul[us ^ 1] = 130; gKingMul[us] = 85; }
    else if (style == 3) { gKingMul[us] = 130; gKingMul[us ^ 1] = 85; }
    else if (style == 2) { gThreat = 150; gMob = 120; }
    Move legalList[256]; int nl = 0; { Move ml[256]; int c = P.gen(ml, false); for (int i = 0; i < c; i++) if (P.legal(ml[i])) legalList[nl++] = ml[i]; }
    auto out = [&](Move m, int score, int dep, U64 nodes) {
        io[0] = mfrom(m) ^ 56; io[1] = mto(m) ^ 56; io[2] = (mflag(m) & 8) ? (KNIGHT + (mflag(m) & 3) + 1) : 0;
        io[3] = score; io[4] = dep; io[5] = (int32_t)std::min<U64>(nodes, 2000000000ULL); io[6] = 1;
    };
    if (!nl) { io[6] = 0; return; }
    if (mode == 0) { out(legalList[(int)(rnd() * nl) % nl], 0, 0, 0); return; }
    Limits L; double budget = std::max(10, ms);
    L.hard = budget; L.soft = budget * 0.55; L.maxDepth = std::max(1, std::min(depth > 0 ? depth : 64, 64));
    if (mode == 1) { L.qLimit = qd; L.soft = budget * 0.9; }
    Engine::Result r = E.think(L, nullptr);
    Move best = r.move; int score = r.score;
    if (mode == 1 && nl > 1 && T > 0) {
        double Tcp = T / 1000.0;
        if (Tcp >= 3 || oops > 0 || mateP > 0) {
            // score every root move at a shallow depth, then pick with noise / blunders
            int sd = std::max(1, r.depth - 1); int sc[256]; double deadline = nowMs() + budget * 0.5; bool ok = true;
            Limits L2; L2.maxDepth = sd; L2.hard = 1e18; L2.qLimit = qd; E.lim = L2; E.stop = false;
            SS *ss = &E.ssArr[4];
            for (int i = 0; i < nl && ok; i++) {
                if (nowMs() > deadline) { ok = false; break; }
                Move m = legalList[i]; E.tt.gen = (E.tt.gen + 1) & 63;
                ss->move = m; ss->pc = P.board[mfrom(m)]; ss->ch = nullptr;
                P.doMove(m); int w = std::max(1, sd - 1); (ss + 1)->ply = 1; E.nodes = 0; E.t0 = nowMs(); E.lim.hard = 1e18;
                sc[i] = -E.search<false>(-INF, INF, w, ss + 1, false); P.undoMove(m);
            }
            if (ok) {
                int bs = -INF; for (int i = 0; i < nl; i++) bs = std::max(bs, sc[i]);
                int pick = -1; double pb = -1e18;
                bool dropMate = rnd() < mateP / 1000.0;
                for (int i = 0; i < nl; i++) {
                    if (dropMate && sc[i] >= MATE_BOUND && nl > 1) continue;
                    double v = sc[i] + Tcp * (rnd() + rnd() - 1.0) * 1.5; if (v > pb) { pb = v; pick = i; }
                }
                if (pick >= 0) { best = legalList[pick]; score = sc[pick]; }
                if (rnd() < oops / 1000.0) {
                    int c[256], k = 0; for (int i = 0; i < nl; i++) if (sc[i] >= bs - 250 && legalList[i] != best) c[k++] = i;
                    if (k) { int j = c[(int)(rnd() * k) % k]; best = legalList[j]; score = sc[j]; }
                }
            }
        }
    }
    out(best, score, r.depth, E.nodes);
}
}  // extern "C"

// =============================================================================
//  Native UCI front-end
// =============================================================================
#ifndef __wasm__
static std::string mvStr(Move m) {
    std::string s; s += (char)('a' + (mfrom(m) & 7)); s += (char)('1' + (mfrom(m) >> 3)); s += (char)('a' + (mto(m) & 7)); s += (char)('1' + (mto(m) >> 3));
    if (mflag(m) & 8) s += "nbrq"[mflag(m) & 3]; return s;
}
static Move parseMove(Position &p, const std::string &s) {
    Move ml[256]; int n = p.gen(ml, false);
    for (int i = 0; i < n; i++) if (p.legal(ml[i]) && mvStr(ml[i]) == s) return ml[i];
    return 0;
}
int main(int argc, char **argv) {
    Engine &E = eng(); const char *START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    E.pos.setFen(START); E.printInfo = true;
    if (argc > 1 && std::string(argv[1]) == "bench") {
        const char *fens[] = {START, "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"};
        U64 tot = 0; double t = nowMs(); E.printInfo = false;
        for (auto f : fens) { E.pos.setFen(f); Limits L; L.maxDepth = 13; E.tt.clear(); E.clearHistory(); E.think(L, nullptr); tot += E.nodes; }
        double el = nowMs() - t; std::printf("%llu nodes %d nps\n", (unsigned long long)tot, (int)(tot / (el / 1000))); return 0;
    }
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream is(line); std::string cmd; is >> cmd;
        if (cmd == "uci") { std::puts("id name PX 4\nid author PX\noption name Hash type spin default 64 min 1 max 4096\nuciok"); }
        else if (cmd == "isready") std::puts("readyok");
        else if (cmd == "ucinewgame") { E.tt.clear(); E.clearHistory(); }
        else if (cmd == "setoption") { std::string t, name, val; is >> t >> name >> t >> val; if (name == "Hash") E.tt.resize(std::max(1, atoi(val.c_str()))); }
        else if (cmd == "position") {
            std::string t; is >> t;
            if (t == "startpos") E.pos.setFen(START); else { std::string f, x; while (is >> x && x != "moves") f += x + " "; E.pos.setFen(f); if (x == "moves") is.clear(), is.seekg(-6, std::ios::cur); }
            std::size_t mp = line.find(" moves "); if (mp != std::string::npos) { std::istringstream ms(line.substr(mp + 7)); std::string mv; while (ms >> mv) { Move m = parseMove(E.pos, mv); if (m) E.pos.doMove(m); } }
        }
        else if (cmd == "go") {
            std::string t; int wt = -1, bt = -1, wi = 0, bi = 0, mt = -1, dp = 64, mtg = 30; U64 nd = ~0ULL; bool inf = false;
            while (is >> t) { if (t == "wtime") is >> wt; else if (t == "btime") is >> bt; else if (t == "winc") is >> wi; else if (t == "binc") is >> bi;
                else if (t == "movetime") is >> mt; else if (t == "depth") is >> dp; else if (t == "nodes") is >> nd; else if (t == "movestogo") is >> mtg; else if (t == "infinite") inf = true; }
            Limits L; L.maxDepth = dp; L.maxNodes = nd; int me = E.pos.stm ? bt : wt, inc = E.pos.stm ? bi : wi;
            if (mt >= 0) { L.hard = mt; L.soft = mt * 0.9; }
            else if (me >= 0) { double base = me / (double)std::max(10, std::min(mtg, 40)) + inc * 0.8; L.soft = std::min(base, me * 0.3); L.hard = std::min(base * 3.5, me * 0.6); }
            else if (!inf) { L.soft = L.hard = 1e18; }
            auto r = E.think(L, nullptr);
            std::printf("bestmove %s\n", r.move ? mvStr(r.move).c_str() : "0000"); std::fflush(stdout);
        }
        else if (cmd == "perft") { int d; is >> d; double t = nowMs(); U64 n = perft(E.pos, d); std::printf("perft %d = %llu (%d ms)\n", d, (unsigned long long)n, (int)(nowMs() - t)); }
        else if (cmd == "eval") std::printf("eval %d\n", evaluate(E.pos));
        else if (cmd == "quit") break;
        std::fflush(stdout);
    }
}
#endif

// ---- test helpers (only with -DPX_TEST): rules support for self-play harnesses
#ifdef PX_TEST
extern "C" {
int px_legal(int32_t *io, int32_t *out) {  // out: from,to,promo triplets
    eng(); Position p; p.setABI(io); Move ml[256]; int n = p.gen(ml, false), c = 0;
    for (int i = 0; i < n; i++) if (p.legal(ml[i])) { out[c * 3] = mfrom(ml[i]) ^ 56; out[c * 3 + 1] = mto(ml[i]) ^ 56; out[c * 3 + 2] = (mflag(ml[i]) & 8) ? (mflag(ml[i]) & 3) + 2 : 0; c++; }
    return c;
}
int px_make(int32_t *io, int from, int to, int promo) {  // returns 1 if applied (and updates io), 0 if illegal
    eng(); Position p; p.setABI(io); Move ml[256]; int n = p.gen(ml, false);
    for (int i = 0; i < n; i++) {
        Move m = ml[i]; if (!p.legal(m) || (mfrom(m) ^ 56) != from || (mto(m) ^ 56) != to) continue;
        int pr = (mflag(m) & 8) ? (mflag(m) & 3) + 2 : 0; if (pr != promo) continue;
        bool blk = p.stm; p.doMove(m);
        for (int s = 0; s < 64; s++) { int v = p.board[s]; io[s ^ 56] = v == NOPC ? 0 : (v >> 1) + 1 + ((v & 1) ? 8 : 0); }
        io[64] = p.stm; io[65] = p.st().castle; io[66] = p.st().ep >= 0 ? (p.st().ep ^ 56) : -1; io[67] = p.st().rule50; if (blk) io[68]++;
        return 1;
    }
    return 0;
}
int px_incheck(int32_t *io) { eng(); Position p; p.setABI(io); return p.checkers() != 0; }
}
#endif
