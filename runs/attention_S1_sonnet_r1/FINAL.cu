typedef unsigned long long u64;
#define LOG2E 1.4426950408889634f
#define ALL 0xffffffffu
extern __shared__ __align__(16) float4 smem[];

__device__ __forceinline__ void cp16(float4* dst, const float* src) {
  unsigned a = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(a), "l"(src) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cpwait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

__device__ __forceinline__ float4 slow4(const float* p, int c0, int d) {
  float4 v;
  v.x = c0     < d ? p[c0]     : 0.f;
  v.y = c0 + 1 < d ? p[c0 + 1] : 0.f;
  v.z = c0 + 2 < d ? p[c0 + 2] : 0.f;
  v.w = c0 + 3 < d ? p[c0 + 3] : 0.f;
  return v;
}

template <int DT, int BQ>
__device__ __forceinline__ void body(const float* Q, const float* K, const float* V, float* O,
    int H, int Nq, int Nk, int d, float scale,
    long long qs0, long long qs1, long long qs2, long long ks0, long long ks1, long long ks2,
    long long vs0, long long vs1, long long vs2, long long os0, long long os1, long long os2) {
  constexpr int BK = 64, RI = 8, D4 = DT / 4, RG = BQ / RI, NT = RG * 16;
  constexpr int NE = D4 / 8, GH = 8;
  constexpr int QST = BQ + 1, KST = BK + 1, PST = BQ + 1;
  float4* Qs = smem;
  float4* Ks = Qs + D4 * QST;
  float4* Vs = Ks + D4 * KST;
  float4* Pt = Vs + BK * D4;
  const int t = threadIdx.x, x = t & 7, hf = (t >> 3) & 1, rg = t >> 4;
  // block order: groups of GH heads, inside a group the longest query blocks first
  const int nb = (Nq + BQ - 1) / BQ, nh = gridDim.x / nb;
  const int grp = blockIdx.x / (GH * nb), loc = blockIdx.x - grp * GH * nb;
  const int gsz = min(GH, nh - grp * GH);
  const int qb = nb - 1 - loc / gsz, head = grp * GH + loc % gsz;
  const int q0 = qb * BQ;
  const int b = head / H, h = head % H;
  const float* Qb = Q + b * qs0 + h * qs1;
  const float* Kb = K + b * ks0 + h * ks1;
  const float* Vb = V + b * vs0 + h * vs1;
  float* Ob = O + b * os0 + h * os1;
  const bool fq = d == DT && ((u64)Qb & 15) == 0 && (qs2 & 3) == 0;
  const bool fk = d == DT && ((u64)Kb & 15) == 0 && (ks2 & 3) == 0;
  const bool fv = d == DT && ((u64)Vb & 15) == 0 && (vs2 & 3) == 0;
  const bool fo = d == DT && ((u64)Ob & 15) == 0 && (os2 & 3) == 0;
  const float qsc = scale * LOG2E;

  for (int it = t; it < BQ * D4; it += NT) {
    const int k4 = it % D4, r = it / D4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (q0 + r < Nq) {
      const float* p = Qb + (long long)(q0 + r) * qs2;
      v = fq ? __ldg((const float4*)(p + 4 * k4)) : slow4(p, 4 * k4, d);
    }
    v.x *= qsc; v.y *= qsc; v.z *= qsc; v.w *= qsc;
    Qs[k4 * QST + r] = v;
  }

  auto loadK = [&](int kt0) {
    for (int it = t; it < BK * D4; it += NT) {
      const int k4 = it % D4, c = it / D4;
      float4* dst = Ks + k4 * KST + c;
      if (kt0 + c < Nk) {
        const float* p = Kb + (long long)(kt0 + c) * ks2;
        if (fk) cp16(dst, p + 4 * k4); else *dst = slow4(p, 4 * k4, d);
      } else *dst = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  };
  auto loadV = [&](int kt0) {
    for (int it = t; it < BK * D4; it += NT) {
      float4* dst = Vs + it;
      const int d4 = it % D4, c = it / D4;
      if (kt0 + c < Nk) {
        const float* p = Vb + (long long)(kt0 + c) * vs2;
        if (fv) cp16(dst, p + 4 * d4); else *dst = slow4(p, 4 * d4, d);
      } else *dst = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  };

  const float NINF = __int_as_float(0xff800000);
  float o[RI][NE * 4], m[RI], l[RI];
#pragma unroll
  for (int i = 0; i < RI; i++) {
    m[i] = NINF; l[i] = 0.f;
#pragma unroll
    for (int c = 0; c < NE * 4; c++) o[i][c] = 0.f;
  }
  int lastk = min(min(q0 + BQ, Nq), Nk) - 1;
  const int ntile = lastk / BK + 1;
  const int lim0 = min(q0, Nk - 1);
  const int k4base = hf * (D4 / 2);

  loadK(0); commit();
  for (int tile = 0; tile < ntile; tile++) {
    const int kt0 = tile * BK;
    cpwait();
    __syncthreads();   // K of this tile visible; every warp is done reading Vs
    loadV(kt0); commit();

    float sk[RI][4];
    {
      float s[RI][8];
#pragma unroll
      for (int i = 0; i < RI; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) s[i][j] = 0.f;
      for (int n = 0; n < D4 / 2; n++) {
        const int k4 = k4base + n;
        float4 qv[RI];
#pragma unroll
        for (int i = 0; i < RI; i++) qv[i] = Qs[k4 * QST + rg + RG * i];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float4 kv = Ks[k4 * KST + x + 8 * j];
#pragma unroll
          for (int i = 0; i < RI; i++) {
            s[i][j] = fmaf(qv[i].x, kv.x, s[i][j]);
            s[i][j] = fmaf(qv[i].y, kv.y, s[i][j]);
            s[i][j] = fmaf(qv[i].z, kv.z, s[i][j]);
            s[i][j] = fmaf(qv[i].w, kv.w, s[i][j]);
          }
        }
      }
      // exchange: this lane keeps keys 4*hf..4*hf+3
#pragma unroll
      for (int i = 0; i < RI; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const float snd = hf ? s[i][j] : s[i][4 + j];
          const float mine = hf ? s[i][4 + j] : s[i][j];
          sk[i][j] = mine + __shfl_xor_sync(ALL, snd, 8);
        }
    }
    cpwait();
    __syncthreads();   // V of this tile visible; every warp is done reading Ks
    if (tile + 1 < ntile) { loadK(kt0 + BK); commit(); }

    if (kt0 + BK - 1 > lim0) {
#pragma unroll
      for (int i = 0; i < RI; i++) {
        const int lim = min(q0 + rg + RG * i, Nk - 1) - kt0 - x - 32 * hf;
#pragma unroll
        for (int j = 0; j < 4; j++) if (8 * j > lim) sk[i][j] = NINF;
      }
    }
    float al[RI];
#pragma unroll
    for (int i = 0; i < RI; i++) {
      float mt = fmaxf(fmaxf(sk[i][0], sk[i][1]), fmaxf(sk[i][2], sk[i][3]));
      mt = fmaxf(mt, __shfl_xor_sync(ALL, mt, 1));
      mt = fmaxf(mt, __shfl_xor_sync(ALL, mt, 2));
      mt = fmaxf(mt, __shfl_xor_sync(ALL, mt, 4));
      mt = fmaxf(mt, __shfl_xor_sync(ALL, mt, 8));
      const float mn = fmaxf(m[i], mt);
      al[i] = exp2f(m[i] - mn);
      m[i] = mn;
#pragma unroll
      for (int j = 0; j < 4; j++) sk[i][j] = exp2f(sk[i][j] - mn);
      float ls = (sk[i][0] + sk[i][1]) + (sk[i][2] + sk[i][3]);
      ls += __shfl_xor_sync(ALL, ls, 1);
      ls += __shfl_xor_sync(ALL, ls, 2);
      ls += __shfl_xor_sync(ALL, ls, 4);
      ls += __shfl_xor_sync(ALL, ls, 8);
      l[i] = l[i] * al[i] + ls;
    }
    // the P rows of this warp are written and read only by this warp
#pragma unroll
    for (int i = 0; i < RI; i++)
      Pt[(hf * 8 + x) * PST + rg + RG * i] = make_float4(sk[i][0], sk[i][1], sk[i][2], sk[i][3]);
    __syncwarp();

#pragma unroll
    for (int i = 0; i < RI; i++)
#pragma unroll
      for (int c = 0; c < NE * 4; c++) o[i][c] *= al[i];
    for (int n = 0; n < 8; n++) {
      const int j4 = hf * 8 + n;
      const int kb = n + 32 * hf;
      float4 pv[RI];
#pragma unroll
      for (int i = 0; i < RI; i++) pv[i] = Pt[j4 * PST + rg + RG * i];
#pragma unroll
      for (int u = 0; u < 4; u++) {
#pragma unroll
        for (int e = 0; e < NE; e++) {
          const float4 v = Vs[(kb + 8 * u) * D4 + x + 8 * e];
#pragma unroll
          for (int i = 0; i < RI; i++) {
            const float p = u == 0 ? pv[i].x : u == 1 ? pv[i].y : u == 2 ? pv[i].z : pv[i].w;
            float* oo = &o[i][4 * e];
            oo[0] = fmaf(p, v.x, oo[0]); oo[1] = fmaf(p, v.y, oo[1]);
            oo[2] = fmaf(p, v.z, oo[2]); oo[3] = fmaf(p, v.w, oo[3]);
          }
        }
      }
    }
  }

  // reduce the two key halves: lane hf writes float4 columns [hf*NE/2, (hf+1)*NE/2)
#pragma unroll
  for (int i = 0; i < RI; i++) {
    float res[NE * 2];
#pragma unroll
    for (int c = 0; c < NE * 2; c++) {
      const float snd = hf ? o[i][c] : o[i][NE * 2 + c];
      const float mine = hf ? o[i][NE * 2 + c] : o[i][c];
      res[c] = mine + __shfl_xor_sync(ALL, snd, 8);
    }
    const int r = rg + RG * i;
    if (q0 + r >= Nq) continue;
    const float inv = 1.f / l[i];
    float* op = Ob + (long long)(q0 + r) * os2;
#pragma unroll
    for (int e = 0; e < NE / 2; e++) {
      const int col = 4 * (x + 8 * (e + hf * (NE / 2)));
      if (fo) {
        *(float4*)(op + col) = make_float4(res[4 * e] * inv, res[4 * e + 1] * inv,
                                           res[4 * e + 2] * inv, res[4 * e + 3] * inv);
      } else {
#pragma unroll
        for (int c = 0; c < 4; c++) if (col + c < d) op[col + c] = res[4 * e + c] * inv;
      }
    }
  }
}

#define PARAMS const float* Q, const float* K, const float* V, float* O, int H, int Nq, int Nk, int d, float scale, \
    long long qs0, long long qs1, long long qs2, long long ks0, long long ks1, long long ks2, \
    long long vs0, long long vs1, long long vs2, long long os0, long long os1, long long os2
#define ARGS Q, K, V, O, H, Nq, Nk, d, scale, qs0, qs1, qs2, ks0, ks1, ks2, vs0, vs1, vs2, os0, os1, os2

extern "C" __global__ void attn64(PARAMS) { body<64, 128>(ARGS); }
extern "C" __global__ void attn128(PARAMS) { body<128, 32>(ARGS); }
