def launch(k, Q, K, V, O, ws):
    B, H, Nq, d = Q.shape[0], Q.shape[1], Q.shape[2], Q.shape[3]
    Nk = K.shape[2]
    if d <= 64:
        k.attn_b(grid=(cdiv(Nq, 128) * B * H, 1, 1), block=(128, 1, 1), smem=61440,
                 args=[Q, K, V, O, H, Nq, Nk, d, f32(1.0 / d ** 0.5),
                       i64(Q.stride(0)), i64(Q.stride(1)), i64(Q.stride(2)),
                       i64(K.stride(0)), i64(K.stride(1)), i64(K.stride(2)),
                       i64(V.stride(0)), i64(V.stride(1)), i64(V.stride(2)),
                       i64(O.stride(0)), i64(O.stride(1)), i64(O.stride(2))])
    else:
        k.attn128(grid=(cdiv(Nq, 64) * B * H, 1, 1), block=(128, 1, 1), smem=62464,
                  args=[Q, K, V, O, H, Nq, Nk, d, f32(1.0 / d ** 0.5),
                        i64(Q.stride(0)), i64(Q.stride(1)), i64(Q.stride(2)),
                        i64(K.stride(0)), i64(K.stride(1)), i64(K.stride(2)),
                        i64(V.stride(0)), i64(V.stride(1)), i64(V.stride(2)),
                        i64(O.stride(0)), i64(O.stride(1)), i64(O.stride(2))])
