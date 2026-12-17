def launch(k, Q, K, V, O, ws):
    B, H, Nq, d = Q.shape[0], Q.shape[1], Q.shape[2], Q.shape[3]
    Nk = K.shape[2]
    sc = f32(1.0 / d ** 0.5)
    q0, q1, q2 = i64(Q.stride(0)), i64(Q.stride(1)), i64(Q.stride(2))
    k0, k1, k2 = i64(K.stride(0)), i64(K.stride(1)), i64(K.stride(2))
    v0, v1, v2 = i64(V.stride(0)), i64(V.stride(1)), i64(V.stride(2))
    o0, o1, o2 = i64(O.stride(0)), i64(O.stride(1)), i64(O.stride(2))
    if d <= 64:
        k.attn64(grid=(cdiv(Nq, 128) * B * H, 1, 1), block=(256, 1, 1), args=[Q, K, V, O, H, Nq, Nk, d, sc, q0, q1, q2, k0, k1, k2, v0, v1, v2, o0, o1, o2], smem=99072)
    else:
        k.attn128(grid=(cdiv(Nq, 32) * B * H, 1, 1), block=(64, 1, 1), args=[Q, K, V, O, H, Nq, Nk, d, sc, q0, q1, q2, k0, k1, k2, v0, v1, v2, o0, o1, o2], smem=91392)
