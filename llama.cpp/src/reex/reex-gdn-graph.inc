// REEX precision graph. Included only from models/delta-net-base.cpp.
// utility to get one slice from the third dimension
// input dim:  [x, y, c, b]
// output dim: [x, y, 1, b]
static ggml_tensor * get_slice_2d(ggml_context * ctx0, ggml_tensor * t, int64_t c) {
    return ggml_view_4d(ctx0, t, t->ne[0], t->ne[1], 1, t->ne[3],
        t->nb[1], t->nb[2], t->nb[3], t->nb[2] * c);
}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_reex_gdn_chunking(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s,
        int           il) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];
    const bool kda = (g->ne[0] == S_k && g->ne[1] == H_k);

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    const float scale = 1.0f / sqrtf(S_k);
    // FIXED_SIM recipe: S / V / Q / K = INT8. Decode δ is not used in prefill.
    const int s_bits = 8;
    const int v_bits = 8;

    q = reex_gdn_step_bf16(ggml_scale(ctx0, q, scale));
    k = reex_gdn_step_bf16(k);
    v = reex_gdn_step_bf16(v);
    g = reex_gdn_step_bf16(g);
    b = reex_gdn_step_bf16(b);
    s = reex_gdn_step_bf16(s);

    cb(q, "q_in", il);
    cb(k, "k_in", il);
    cb(v, "v_in", il);
    cb(b, "b_in", il);
    cb(g, "g_in", il);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    k = ggml_permute(ctx0, k, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    v = ggml_permute(ctx0, v, 0, 2, 1, 3); // [S_v, n_tokens, H_v, n_seqs]
    g = ggml_permute(ctx0, g, 0, 2, 1, 3); // [g_0, n_tokens, H_v, n_seqs]
    b = ggml_permute(ctx0, b, 0, 2, 1, 3); // [  1, n_tokens, H_v, n_seqs]

    const int CS = kda ? 16 : 64; // chunk size

    const int pad = (CS - n_tokens % CS) % CS;
    const int n_chunks = (n_tokens + pad) / CS;

    q = ggml_pad(ctx0, q, 0, pad, 0, 0);
    k = ggml_pad(ctx0, k, 0, pad, 0, 0);
    v = ggml_pad(ctx0, v, 0, pad, 0, 0);
    g = ggml_pad(ctx0, g, 0, pad, 0, 0);
    b = ggml_pad(ctx0, b, 0, pad, 0, 0);

    ggml_tensor * v_b = reex_gdn_step_bf16(ggml_mul(ctx0, v, b));
    ggml_tensor * k_b = reex_gdn_step_bf16(ggml_mul(ctx0, k, b));

    cb(v_b, "v_b", il);
    cb(k_b, "k_b", il);

    q   = ggml_reshape_4d(ctx0, q,   S_k, CS, n_chunks, H_k * n_seqs);
    k   = ggml_reshape_4d(ctx0, k,   S_k, CS, n_chunks, H_k * n_seqs);
    k_b = ggml_reshape_4d(ctx0, k_b, S_k, CS, n_chunks, H_v * n_seqs);
    v   = ggml_reshape_4d(ctx0, v,   S_v, CS, n_chunks, H_v * n_seqs);
    v_b = ggml_reshape_4d(ctx0, v_b, S_v, CS, n_chunks, H_v * n_seqs);

    g = ggml_reshape_4d(ctx0, g, g->ne[0], CS, n_chunks, H_v * n_seqs);
    b = ggml_reshape_4d(ctx0, b, 1,        CS, n_chunks, H_v * n_seqs);

    // [CS, g_0, n_chunks, H_v * n_seqs]
    // TODO: extend ggml_cumsum with axis parameter to avoid transpose
    ggml_tensor * g_cs = reex_gdn_step_bf16(ggml_cumsum(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, g))));
    cb(g_cs, "g_cs", il);

    ggml_tensor * kb = nullptr;
    ggml_tensor * kq = nullptr;
    if (kda) {
        const int64_t CHB = n_chunks * H_k * n_seqs;

        ggml_tensor * g_cs_i = ggml_reshape_4d(ctx0, g_cs, CS, 1, S_k, CHB);  // [chunk_size, 1, S_k, CHB]
        ggml_tensor * g_cs_j = ggml_reshape_4d(ctx0, g_cs, 1, CS, S_k, CHB);  // [1, chunk_size, S_k, CHB]

        g_cs_j = ggml_repeat_4d(ctx0, g_cs_j, CS, CS, S_k, CHB);  // [1, chunk_size, S_k, CHB] -> [chunk_size, chunk_size, S_k, CHB]

        // decay_mask [chunk_size,chunk_size,S_k,CHB]
        ggml_tensor * decay_mask;
        decay_mask = reex_gdn_step_bf16(ggml_sub(ctx0, g_cs_j, g_cs_i));
        decay_mask = reex_gdn_step_bf16(ggml_tri(ctx0, decay_mask, GGML_TRI_TYPE_LOWER_DIAG));
        decay_mask = reex_gdn_step_bf16(ggml_exp(ctx0, decay_mask));
        cb(decay_mask, "decay_mask", il);

        // decay_mask [S_k,BT_j,BT_i,CHB] *Note* second and third chunk_sizes are switched
        decay_mask = ggml_cont_4d(ctx0, ggml_permute(ctx0, decay_mask, 2, 1, 0, 3), S_k, CS, CS, CHB);

        ggml_tensor * k_b_i = ggml_reshape_4d(ctx0, k_b, S_k, CS,  1, CHB);
        ggml_tensor * k_j   = ggml_reshape_4d(ctx0, k,   S_k,  1, CS, CHB);
        ggml_tensor * q_i   = ggml_reshape_4d(ctx0, q,   S_k, CS,  1, CHB);

        ggml_tensor * decay_k_b_i = reex_gdn_step_bf16(ggml_mul(ctx0, decay_mask, k_b_i));
        ggml_tensor * decay_q_i   = reex_gdn_step_bf16(ggml_mul(ctx0, decay_mask, q_i));

        // decay_k_b_i [S,BT,BT,CHB] @ k_j [S,1,BT,CHB] = Akk [BT,1,BT,CHB]
        // W-side = K/V tile (online Q8); Q/P-side stays BF16.
        kb = reex_gdn_step_bf16(reex_gdn_mul_mat_fixed(decay_k_b_i, k_j, 8, 8, true));
        kq = reex_gdn_step_bf16(reex_gdn_mul_mat_fixed(decay_q_i,   k_j, 8, 8, false));

        kb = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_4d(ctx0, kb, CS, CS, n_chunks, H_v * n_seqs)));
        kq = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_4d(ctx0, kq, CS, CS, n_chunks, H_v * n_seqs)));
    } else {
        ggml_tensor * g_cs_i = g_cs;
        ggml_tensor * g_cs_j = ggml_reshape_4d(ctx0, g_cs, 1, CS, n_chunks, H_v * n_seqs);

        g_cs_j = ggml_repeat_4d(ctx0, g_cs_j, CS, CS, n_chunks, H_v * n_seqs);

        // [CS, CS, n_chunks, H_v * n_seqs]
        ggml_tensor * decay_mask;
        decay_mask = reex_gdn_step_bf16(ggml_sub(ctx0, g_cs_j, g_cs_i));
        decay_mask = reex_gdn_step_bf16(ggml_tri(ctx0, decay_mask, GGML_TRI_TYPE_LOWER_DIAG));
        decay_mask = reex_gdn_step_bf16(ggml_exp(ctx0, decay_mask));
        cb(decay_mask, "decay_mask", il);

        // [CS, CS, n_chunks, H_k * n_seqs]
        kb = reex_gdn_step_bf16(reex_gdn_mul_mat_fixed(k,  k_b, 8, 8, true));
        kb = reex_gdn_step_bf16(ggml_mul    (ctx0, kb, decay_mask));

        // [CS, CS, n_chunks, H_k * n_seqs]
        kq = reex_gdn_step_bf16(reex_gdn_mul_mat_fixed(k, q, 8, 8, true));
        kq = reex_gdn_step_bf16(ggml_mul(ctx0, kq, decay_mask));
    }

    kq = reex_gdn_step_bf16(ggml_tri(ctx0, kq, GGML_TRI_TYPE_LOWER_DIAG));
    cb(kq, "kq", il);

    // [CS, CS, n_chunks, H_k * n_seqs]
    ggml_tensor * attn;
    attn = reex_gdn_step_bf16(ggml_tri(ctx0, kb, GGML_TRI_TYPE_LOWER));
    cb(attn, "attn", il);

    ggml_tensor * identity;
    identity = ggml_view_1d(ctx0, attn, CS, 0);
    identity = ggml_fill   (ctx0, identity, 1.0f);
    identity = ggml_diag   (ctx0, identity);

    ggml_tensor * lhs = reex_gdn_step_bf16(ggml_add(ctx0, attn, identity));
    cb(lhs, "dnet_add_ch_lhs", il);

    attn = reex_gdn_step_bf16(ggml_neg(ctx0, attn));
    cb(attn, "attn_pre_solve", il);

    // solve_tri is F32-only; roundtrip its inputs above and its output here.
    ggml_tensor * lin_solve = ggml_solve_tri(ctx0, lhs, attn, true, true, false);
    lin_solve = reex_gdn_step_bf16(lin_solve);
    attn = reex_gdn_step_bf16(ggml_add(ctx0, lin_solve, identity));
    cb(attn, "dnet_add_ch_attn_solved", il); // [CS, CS, n_chunks, H_k * n_seqs]

    // [S_v, CS, n_chunks, H_v * n_seqs]
    v = reex_gdn_step_bf16(reex_gdn_mul_mat_fixed(ggml_cont(ctx0, ggml_transpose(ctx0, v_b)), attn, v_bits, 8, true));

    // [CS, 1, n_chunks, H_v * n_seqs] KDA: [CS, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * g_exp = reex_gdn_step_bf16(ggml_exp(ctx0, g_cs));

    k_b = ggml_cont(ctx0, ggml_transpose(ctx0, k_b));

    // [CS, S_k, n_chunks, H_k * n_seqs]
    ggml_tensor * kbg = reex_gdn_step_bf16(ggml_mul(ctx0, k_b, g_exp));
    cb(kbg, "k_beta_g_exp", il);

    // [S_k, CS, n_chunks, H_k * n_seqs]
    ggml_tensor * k_cd = reex_gdn_step_bf16(reex_gdn_mul_mat_fixed(kbg, attn, 8, 8, true));
    cb(k_cd, "k_cumdecay", il);

    // [1, CS, n_chunks, H_k * n_seqs] KDA: [S_k, CS, n_chunks, H_k * n_seqs]
    ggml_tensor * g_exp_t = ggml_cont(ctx0, ggml_transpose(ctx0, g_exp));
    ggml_tensor * q_g_exp = reex_gdn_step_bf16(ggml_mul(ctx0, q, g_exp_t));

    // vectorized calculation of key_gdiff
    // improved from the chunked version:
    //   g_last = torch.clamp(g_cum[:, :, -1], max=50.0).exp().unsqueeze(-1).unsqueeze(-1)
    //   g_diff = torch.clamp(g_cum[:, :, -1:] - g_cum, max=50.0).exp()
    //   key_gdiff = key * g_diff.unsqueeze(-1)
    //   kgdmulvnew = (key_gdiff).transpose(-1, -2) @ v_new
    //   last_recurrent_state = last_recurrent_state * g_last + kgdmulvnew

    // get last element in g_cumsum along CS dimension (ne0)
    // example: [[x, y, z, ..., last], ...] -> [[last], ...]
    // [1, 1, n_chunks, H_v * n_seqs] KDA: [1, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * g_last = ggml_view_4d(ctx0, g_cs, 1, g_cs->ne[1], g_cs->ne[2], g_cs->ne[3],
            g_cs->nb[1],
            g_cs->nb[2],
            g_cs->nb[3],
            ggml_row_size(g_cs->type, g_cs->ne[0] - 1));
    cb(g_last, "g_last", il);

    // [1, 1, n_chunks, H_v * n_seqs] KDA: [S_k, 1, n_chunks, H_v * n_seqs]
    ggml_tensor * g_last_exp_t = ggml_transpose(ctx0, reex_gdn_step_bf16(ggml_exp(ctx0, g_last)));
    cb(g_last_exp_t, "g_last_exp_t", il);

    // [CS, 1, n_chunks, H_v * n_seqs] KDA: [CS, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * g_diff = reex_gdn_step_bf16(ggml_sub(ctx0, g_cs, g_last));
    g_diff = reex_gdn_step_bf16(ggml_neg(ctx0, g_diff));
    cb(g_diff, "g_diff", il);

    ggml_tensor * g_diff_exp_t = ggml_cont(ctx0, ggml_transpose(ctx0, reex_gdn_step_bf16(ggml_exp(ctx0, g_diff))));

    // [S_k, CS, n_chunks, H_v * n_seqs]
    ggml_tensor * kg = reex_gdn_step_bf16(ggml_mul(ctx0, k, g_diff_exp_t));
    cb(kg, "key_gdiff", il);

    // [CS, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * kg_t = ggml_cont(ctx0, ggml_transpose(ctx0, kg));
    cb(kg_t, "key_gdiff_t", il);

    s = ggml_reshape_4d(ctx0, s, S_v, S_v, 1, H_v * n_seqs);
    cb(s, "dnet_add_ch_state", il);

    // [CS, S_v, n_chunks, H_v * n_seqs]
    ggml_tensor * v_t = ggml_cont(ctx0, ggml_transpose(ctx0, v));

    for (int64_t chunk = 0; chunk < n_chunks; chunk++) {
        ggml_tensor * ch_k_cd    = get_slice_2d(ctx0, k_cd,    chunk); // [S_k,  CS, 1, H_k * n_seqs]
        ggml_tensor * ch_v_t     = get_slice_2d(ctx0, v_t,     chunk); // [ CS, S_v, 1, H_v * n_seqs]
        ggml_tensor * ch_kq      = get_slice_2d(ctx0, kq,      chunk); // [ CS,  CS, 1, H_k * n_seqs]
        ggml_tensor * ch_q_g_exp = get_slice_2d(ctx0, q_g_exp, chunk); // [S_k,  CS, 1, H_k * n_seqs]
        ggml_tensor * ch_kg_t    = get_slice_2d(ctx0, kg_t,    chunk); // [ CS, S_k, 1, H_v * n_seqs]

        // [CS, S_v, 1, H_v * n_seqs]
        ggml_tensor * v_t_p = reex_gdn_step_bf16(reex_gdn_mul_mat_fixed(ch_k_cd, s, 8, s_bits, false));
        cb(v_t_p, "v_prime", il);

        // [CS, S_v, 1, H_v * n_seqs]
        ggml_tensor * v_t_new = reex_gdn_step_bf16(ggml_sub(ctx0, ch_v_t, v_t_p));
        cb(v_t_new, "v_t_new", il);

        // [S_v, CS, 1, H_v * n_seqs]
        ggml_tensor * v_attn = reex_gdn_step_bf16(reex_gdn_mul_mat_fixed(v_t_new, ch_kq, v_bits, 8, true));
        cb(v_attn, "v_attn", il);

        // [S_v, CS, 1, H_v * n_seqs]
        ggml_tensor * attn_inter = reex_gdn_step_bf16(reex_gdn_mul_mat_fixed(s, ch_q_g_exp, s_bits, 8, false));
        cb(attn_inter, "attn_inter", il);

        // [S_v, CS, 1, H_v * n_seqs]
        ggml_tensor * o_ch = reex_gdn_step_bf16(ggml_add(ctx0, attn_inter, v_attn));
        cb(o_ch, "dnet_add_ch_attn_out", il);

        v = ggml_set_inplace(ctx0, v, o_ch, v->nb[1], v->nb[2], v->nb[3], chunk * v->nb[2]);

        // kgdmulvnew = (key_gdiff).transpose(-1, -2) @ v_new
        // TODO: head broadcast might not work here - probably will need a transpose
        ggml_tensor * kgv = reex_gdn_step_bf16(reex_gdn_mul_mat_fixed(ch_kg_t, v_t_new, 8, v_bits, true)); // [S_k, S_v, 1, H_k * n_seqs]

        // last_recurrent_state = last_recurrent_state * g_last + kgdmulvnew
        ggml_tensor * ch_g_last_exp_t = get_slice_2d(ctx0, g_last_exp_t, chunk);

        s = reex_gdn_step_bf16(ggml_mul(ctx0, s, ch_g_last_exp_t));
        s = reex_gdn_step_bf16(ggml_add(ctx0, s, kgv));
        cb(s, "dnet_add_ch_state", il);
    }

    // truncate padded tokens
    ggml_tensor * o = ggml_view_4d(ctx0, v,
            S_v, n_tokens, H_v, n_seqs,
            ggml_row_size(v->type, S_v),
            ggml_row_size(v->type, S_v * CS * n_chunks),
            ggml_row_size(v->type, S_v * CS * n_chunks * H_v), 0);
    o = ggml_permute  (ctx0, o, 0, 2, 1, 3); // [S_v, H_v, n_tokens, n_seqs]
    s = ggml_reshape_4d(ctx0, s, S_v, S_v, H_v, n_seqs);
    o = reex_gdn_step_bf16(o);
    s = reex_gdn_step_bf16(s);
    cb(s, "output_state", il);

    return {o, s};
}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_reex_gdn_autoregressive(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b, // beta
        ggml_tensor * s, // state
        int           il) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(n_tokens == 1);

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    const float scale = 1.0f / sqrtf(S_k);
    // FIXED_SIM recipe: S × Q/K = INT8×INT8; k × δ = INT8×INT16.
    const int s_bits = 8;
    const int d_bits = 16;
#ifndef GGML_REEX_LINEAR_ATTN_FIXED_SIM
    GGML_UNUSED(s_bits);
#endif

    q = reex_gdn_step_bf16(ggml_scale(ctx0, q, scale));
    k = reex_gdn_step_bf16(k);
    v = reex_gdn_step_bf16(v);
    g = reex_gdn_step_bf16(g);
    b = reex_gdn_step_bf16(b);
    s = reex_gdn_step_bf16(s);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    k = ggml_permute(ctx0, k, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    v = ggml_permute(ctx0, v, 0, 2, 1, 3); // [S_v, n_tokens, H_v, n_seqs]

    cb(q, "q_in", il);
    cb(k, "k_in", il);
    cb(v, "v_in", il);
    cb(b, "b_in", il);
    cb(g, "g_in", il);

    // GDA: [1,  1,  H_v, n_seqs]
    // KDA: [1, S_k, H_v, n_seqs]
    g = ggml_reshape_4d(ctx0, g, 1, g->ne[0], H_v, n_seqs);
    b = ggml_reshape_4d(ctx0, b, 1,        1, H_v, n_seqs);

    // [S_v, S_v, H_v, n_seqs]
    g = reex_gdn_step_bf16(ggml_exp(ctx0, g));
    s = reex_gdn_step_bf16(ggml_mul(ctx0, s, g));

    // [1, S_v, H_v, n_seqs]
    // FIXED_SIM: Sᵀk as tagged F32 MUL_MAT (INT8 S × INT8 k).
    // GDN_STEP_BF16: S×K as BF16×BF16 GEMV (mul_mat), then transpose to the
    // sum_rows(mul(s,k)) layout so the rest of the AR graph is unchanged.
    ggml_tensor * sk;
#ifdef GGML_REEX_LINEAR_ATTN_FIXED_SIM
    sk = reex_gdn_step_bf16(ggml_cont(ctx0, ggml_transpose(ctx0, reex_gdn_mul_mat_fixed(s, k, s_bits, 8))));
#elif defined(GGML_REEX_GDN_STEP_BF16)
    sk = reex_gdn_step_bf16(ggml_cont(ctx0, ggml_transpose(ctx0, reex_gdn_mul_mat(s, k))));
#else
    sk = reex_gdn_step_bf16(ggml_mul     (ctx0, s, k));
    sk = reex_gdn_step_bf16(ggml_sum_rows(ctx0, sk));
#endif

    // [S_v, 1, H_v, n_seqs]
    ggml_tensor * d;
    d = reex_gdn_step_bf16(ggml_sub(ctx0, v, ggml_transpose(ctx0, sk)));
    d = reex_gdn_step_bf16(ggml_mul(ctx0, d, b));

    // [1, S_v, H_v, n_seqs]
    ggml_tensor * d_t;
    d_t = ggml_transpose(ctx0, d);

    // [S_v, S_v, H_v, n_seqs]
    // FIXED_SIM: kδᵀ as tagged MUL (INT8 k × INT16 δ).
    ggml_tensor * kd;
    k  = ggml_repeat(ctx0, k, s);
    kd = reex_gdn_step_bf16(reex_gdn_mul_fixed(k, d_t, 8, d_bits));

    s = reex_gdn_step_bf16(ggml_add(ctx0, s, kd));

    cb(s, "dnet_add_ar_state", il);

#ifdef GGML_REEX_LINEAR_ATTN_FIXED_SIM
    ggml_tensor * o = reex_gdn_step_bf16(ggml_cont(ctx0, ggml_transpose(ctx0, reex_gdn_mul_mat_fixed(s, q, s_bits, 8))));
#elif defined(GGML_REEX_GDN_STEP_BF16)
    ggml_tensor * o = reex_gdn_step_bf16(ggml_cont(ctx0, ggml_transpose(ctx0, reex_gdn_mul_mat(s, q))));
#else
    ggml_tensor * s_q = reex_gdn_step_bf16(ggml_mul     (ctx0, s, q));
    ggml_tensor * o   = reex_gdn_step_bf16(ggml_sum_rows(ctx0, s_q));
#endif

    o = ggml_permute  (ctx0, o, 2, 0, 1, 3); // [S_v, H_v, n_tokens, n_seqs]
    o = reex_gdn_step_bf16(o);
    s = reex_gdn_step_bf16(s);

    return {o, s};
}
