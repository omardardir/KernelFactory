def launch(k, Q, K, V, O, ws):
    B = Q.shape[0]
    H = Q.shape[1]
    Nq = Q.shape[2]
    d = Q.shape[3]
    Nk = K.shape[2]
    if d <= 64:
        nqb = cdiv(Nq, 128)
        nblk = nqb * B * H
        p = Q.data_ptr() % 16 + K.data_ptr() % 16 + V.data_ptr() % 16 + d % 4
        p = p + Q.stride(0) % 4 + Q.stride(1) % 4 + Q.stride(2) % 4
        p = p + K.stride(0) % 4 + K.stride(1) % 4 + K.stride(2) % 4
        p = p + V.stride(0) % 4 + V.stride(1) % 4 + V.stride(2) % 4
        vec = 0
        if p == 0:
            vec = 1
        k.attn64(grid=(nblk, 1, 1), block=(256, 1, 1),
                 args=[Q, K, V, O, H, Nq, Nk, d, nqb, f32(1.0 / d ** 0.5), vec,
                       i64(Q.stride(0)), i64(Q.stride(1)), i64(Q.stride(2)),
                       i64(K.stride(0)), i64(K.stride(1)), i64(K.stride(2)),
                       i64(V.stride(0)), i64(V.stride(1)), i64(V.stride(2)),
                       i64(O.stride(0)), i64(O.stride(1)), i64(O.stride(2))],
                 smem=59904)
    else:
        nqb = cdiv(Nq, 64)
        nblk = nqb * B * H
        k.attn128(grid=(nblk, 1, 1), block=(256, 1, 1),
                  args=[Q, K, V, O, H, Nq, Nk, d, nqb, f32(1.0 / d ** 0.5),
                        i64(Q.stride(0)), i64(Q.stride(1)), i64(Q.stride(2)),
                        i64(K.stride(0)), i64(K.stride(1)), i64(K.stride(2)),
                        i64(V.stride(0)), i64(V.stride(1)), i64(V.stride(2)),
                        i64(O.stride(0)), i64(O.stride(1)), i64(O.stride(2))],
                  smem=61952)
