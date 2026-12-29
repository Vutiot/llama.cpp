// LOCAL TEST ONLY: shared memory and registers hold ivec4 instead of separate ints, so that each load moves 16 bytes.
// Weights use the Q4_0 order for Q4_K as well: low nibbles are values 0..15, high nibbles are values 16..31.

#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require

#if defined(DATA_A_Q8_0)
#define MMQ_A_VECS 2
#else
#define MMQ_A_VECS 1
#endif

#if defined(DATA_A_Q4_K)
#define MMQ_DM_TYPE FLOAT_TYPEV2
#else
#define MMQ_DM_TYPE FLOAT_TYPE
#endif

shared ivec4 buf_a_qs[A_DIRECT ? 1 : BM * BK_STEP * MMQ_A_VECS];
shared MMQ_DM_TYPE buf_a_dm[A_DIRECT ? 1 : BM * BK_STEP];
shared ivec4 buf_b_qs[B_DIRECT ? 1 : BN * BK_STEP * 2];
shared FLOAT_TYPEV2 buf_b_ds[B_DIRECT ? 1 : BN * BK_STEP];

ivec4 cache_a_qs[WMITER * TM * MMQ_A_VECS];
MMQ_DM_TYPE cache_a_dm[WMITER * TM];
ivec4 cache_b_qs[2];
FLOAT_TYPEV2 cache_b_ds;

// iqs: which group of 16 bytes
void block_a_load(const uint ib, const uint iqs, const bool is_in_bounds, out ivec4 q, out MMQ_DM_TYPE dm) {
    q = ivec4(0);
    dm = MMQ_DM_TYPE(0.0f);
    if (is_in_bounds) {
#if defined(DATA_A_Q4_K)
        const uint ib_k = ib / 8;
        const uint sb = ib % 8;
        const uint shift = (sb & 1u) * 4u;
        const uvec4 lo = (data_a_packed128[ib_k].q4k[1 + (sb / 2) * 2    ] >> shift) & 0x0F0F0F0Fu;
        const uvec4 hi = (data_a_packed128[ib_k].q4k[1 + (sb / 2) * 2 + 1] >> shift) & 0x0F0F0F0Fu;
        q = ivec4(lo | (hi << 4));

        // dm, then 12 bytes of scales: 6 bits each for the scale and the minimum
        const uvec4 head = data_a_packed128[ib_k].q4k[0];
        const uint s = (sb & 3u) * 8u;
        uvec2 scale;
        if (sb < 4) {
            scale = (uvec2(head.y, head.z) >> s) & 0x3Fu;
        } else {
            const uint l = head.w >> s;
            scale = uvec2(l & 0xFu, (l >> 4) & 0xFu) | (((uvec2(head.y, head.z) >> s) & 0xC0u) >> 2);
        }
        dm = MMQ_DM_TYPE(unpackHalf2x16(head.x) * vec2(scale));
#else
        [[unroll]] for (uint i = 0; i < 4; i++) {
#if defined(DATA_A_Q8_0)
            q[i] = pack32(i16vec2(data_a_packed16[ib].qs[iqs * 8 + i * 2], data_a_packed16[ib].qs[iqs * 8 + i * 2 + 1]));
#else
            q[i] = int32_t(pack32(u16vec2(data_a_packed16[ib].qs[i * 2], data_a_packed16[ib].qs[i * 2 + 1])));
#endif
        }
        if (iqs == 0) {
            dm = MMQ_DM_TYPE(data_a_packed16[ib].d);
        }
#endif
    }
}

void block_a_to_shmem(const uint buf_ib, const uint ib, const uint iqs, const bool is_in_bounds) {
    ivec4 q;
    MMQ_DM_TYPE dm;
    block_a_load(ib, iqs, is_in_bounds, q, dm);
    buf_a_qs[buf_ib * MMQ_A_VECS + iqs] = q;
    if (iqs == 0) {
        buf_a_dm[buf_ib] = dm;
    }
}

void block_a_direct(const uint reg_ib, const uint ib, const bool is_in_bounds) {
    ivec4 q;
    MMQ_DM_TYPE dm;
    block_a_load(ib, 0, is_in_bounds, q, dm);
    cache_a_dm[reg_ib] = dm;
    cache_a_qs[reg_ib * MMQ_A_VECS] = q;
#if MMQ_A_VECS == 2
    block_a_load(ib, 1, is_in_bounds, q, dm);
    cache_a_qs[reg_ib * MMQ_A_VECS + 1] = q;
#endif
}

void block_a_to_registers(const uint reg_ib, const uint buf_ib) {
    cache_a_dm[reg_ib] = buf_a_dm[buf_ib];
    [[unroll]] for (uint i = 0; i < MMQ_A_VECS; i++) {
        cache_a_qs[reg_ib * MMQ_A_VECS + i] = buf_a_qs[buf_ib * MMQ_A_VECS + i];
    }
}

void block_b_to_shmem(const uint buf_ib, const uint ib, const uint iqs, const bool is_in_bounds) {
    ivec4 q = ivec4(0);
    vec2 ds = vec2(0.0f);
    if (is_in_bounds) {
        q = data_b[ib / 4].qs[(ib % 4) * 2 + iqs];
        if (iqs == 0) {
            ds = vec2(data_b[ib / 4].ds[ib % 4]);
        }
    }
    buf_b_qs[buf_ib * 2 + iqs] = q;
    if (iqs == 0) {
        buf_b_ds[buf_ib] = FLOAT_TYPEV2(ds);
    }
}

void block_b_to_registers(const uint ib) {
    cache_b_ds = buf_b_ds[ib];
    cache_b_qs[0] = buf_b_qs[ib * 2];
    cache_b_qs[1] = buf_b_qs[ib * 2 + 1];
}

void block_b_direct(const uint ib, const bool is_in_bounds) {
    cache_b_ds = FLOAT_TYPEV2(0.0f);
    cache_b_qs[0] = cache_b_qs[1] = ivec4(0);
    if (is_in_bounds) {
        cache_b_ds = FLOAT_TYPEV2(data_b[ib / 4].ds[ib % 4]);
        cache_b_qs[0] = data_b[ib / 4].qs[(ib % 4) * 2];
        cache_b_qs[1] = data_b[ib / 4].qs[(ib % 4) * 2 + 1];
    }
}

ACC_TYPE mmq_dot_product(const uint ib_a) {
#if defined(DATA_A_Q8_0)
    const ivec4 a0 = cache_a_qs[ib_a * 2];
    const ivec4 a1 = cache_a_qs[ib_a * 2 + 1];
#else
    const ivec4 a0 = cache_a_qs[ib_a] & 0x0F0F0F0F;
    const ivec4 a1 = (cache_a_qs[ib_a] >> 4) & 0x0F0F0F0F;
#endif
    int32_t q_sum = 0;
    [[unroll]] for (uint i = 0; i < 4; i++) {
        q_sum += dotPacked4x8EXT(a0[i], cache_b_qs[0][i]);
        q_sum += dotPacked4x8EXT(a1[i], cache_b_qs[1][i]);
    }
#if defined(DATA_A_Q4_K)
    return ACC_TYPE(float(cache_b_ds.x) * float(cache_a_dm[ib_a].x) * float(q_sum) - float(cache_a_dm[ib_a].y) * float(cache_b_ds.y));
#elif defined(DATA_A_Q4_0)
    return ACC_TYPE(float(cache_a_dm[ib_a]) * (float(q_sum) * float(cache_b_ds.x) - 8.0 * float(cache_b_ds.y)));
#else
    return ACC_TYPE(float(q_sum) * float(cache_a_dm[ib_a]) * float(cache_b_ds.x));
#endif
}
