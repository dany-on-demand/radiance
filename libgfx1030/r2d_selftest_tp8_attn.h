/* Opt-in --case tp8_attn: single-device numerical tests for TP8 attention geometry. */
struct Tp8Attention {
    int gqa;
    int qlen, ctx;
    bool sparse = false;
};

/* Each long prefill cycles through four different queries per head. Evaluate each query's
 * causal prefixes incrementally so checking every output is O(context), not O(Q*K). The short
 * fixtures below vary every query across both time and head. */
static constexpr int kTp8QueryCycle = 4;

static void tp8_attention_long_ref(const Tp8Attention& c, const std::vector<uint16_t>& q,
                                  const std::vector<uint8_t>& kv, const int32_t* table,
                                  std::vector<float>& ref) {
    constexpr int hd = 256, bs = 4, rowb = 2 * hd + 4;
    for (int phase = 0; phase < kTp8QueryCycle; ++phase) for (int h = 0; h < c.gqa; ++h) {
        const uint16_t* query = q.data() + (phase * c.gqa + h) * hd;
        float mx = -INFINITY, den = 0.0f, acc[hd]{};
        for (int k = 0; k < c.ctx; ++k) {
            const auto* row = kv.data() + (size_t)(table[k / bs] * bs + k % bs) * rowb;
            _Float16 ks, vs;
            std::memcpy(&ks, row + 2 * hd, sizeof ks);
            std::memcpy(&vs, row + 2 * hd + 2, sizeof vs);
            float dot = 0.0f;
            for (int d = 0; d < hd; ++d) dot += h_bf16(query[d]) * ((int8_t)row[d] * (float)ks);
            const float score = dot * (1.0f / 16.0f);
            const float top = std::max(mx, score), a = std::exp(mx - top), b = std::exp(score - top);
            mx = top;
            den = a * den + b;
            for (int d = 0; d < hd; ++d) acc[d] = a * acc[d] + b * ((int8_t)row[hd + d] * (float)vs);
            const int t = k - (c.ctx - c.qlen);
            if (t >= 0 && t % kTp8QueryCycle == phase) for (int d = 0; d < hd; ++d)
                ref[((size_t)t * c.gqa + h) * hd + d] = acc[d] / den;
        }
    }
}

static bool tp8_attention_close(const std::string& what, const std::vector<uint16_t>& got,
                                const std::vector<float>& ref) {
    /* Same limits as attn_numeric_case (including a separate finite test for poisoned output). */
    constexpr float abs_tol = 1e-3f, rel_tol = 2e-2f;
    size_t bad = 0, first = 0, live = 0;
    float max_err = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        const float diff = std::fabs(h_bf16(got[i]) - ref[i]);
        const float tol = abs_tol + rel_tol * std::fabs(ref[i]);
        live += std::fabs(ref[i]) > tol;
        max_err = std::max(max_err, diff);
        if ((got[i] & 0x7f80u) == 0x7f80u || !std::isfinite(ref[i]) || !(diff <= tol)) {
            if (bad++ == 0) first = i;
        }
    }
    ok(what.c_str(), bad == 0 && live > 0,
       fmt("bad=%zu/%zu first=%zu max_err=%g zero-output-mismatches=%zu", bad, got.size(), first,
           (double)max_err, live));
    return bad == 0 && live > 0;
}

static bool tp8_attention_launch(const RadKernelInfo* row, const std::vector<RadTensor>& ts,
                                 const std::vector<RadParam>& ps) {
    if (!row || !row->launch) { ok("TP8 attention launch", false, "missing device row"); return false; }
    for (const auto& t : ts) if (t.rank && !t.data) {
        ok(row->name, false, "operand allocation failed");
        return false;
    }
    if (g_fail) return false;
    RadArgs a{};
    a.t = ts.data(); a.n_t = (int)ts.size(); a.p = ps.data(); a.n_p = (int)ps.size(); a.world_size = 1;
    if (row->scratch) {
        RadArgs declare{};
        declare.p = a.p; declare.n_p = a.n_p; declare.world_size = 1;
        a.scratch_bytes = row->scratch(&declare);
        if (a.scratch_bytes > 0) a.scratch = dalloc((size_t)a.scratch_bytes);
        if (a.scratch_bytes < 0 || (a.scratch_bytes > 0 && !a.scratch) || g_fail) {
            ok(row->name, false, fmt("scratch sizing/allocation failed: %lld bytes", (long long)a.scratch_bytes));
            return false;
        }
    }
    const int rc = row->launch(&a, (RadStream)nullptr);
    const bool synced = st_stream_sync(nullptr) == hipSuccess;
    ok(row->name, rc == RAD_OK && synced, fmt("rc=%d scratch=%lld bytes", rc, (long long)a.scratch_bytes));
    return rc == RAD_OK && synced;
}

static std::vector<RadParam> tp8_attention_params(const Tp8Attention& c, int seqs, int max_ctx) {
    return { PI("q_len", c.qlen), PI("head_dim", 256), PI("gqa", c.gqa), PI("block_size", 4),
             PI("causal", 1), PI("window", 0), PS("q_dtype", "bf16"), PS("kv_dtype", "i8"),
             PI("n_head", c.gqa), PI("max_seqs", seqs), PI("max_ctx", max_ctx),
             PI("group", 128), PS("act", "sigmoid") };
}

static int tp8_attention_one(const Plugin& pl, const Tp8Attention& c) {
    constexpr int hd = 256, bs = 4, rowb = 2 * hd + 4, topk = 512;
    const int seqs = c.sparse ? 5 : 1, tokens = c.sparse ? seqs : c.qlen;
    const int width = c.gqa * hd, ctx_blocks = (c.ctx + bs - 1) / bs;
    const int pitch = c.sparse ? topk + 1 : ctx_blocks;
    const int blocks = ctx_blocks + 17;
    const size_t nel = (size_t)tokens * width;
    std::vector<int32_t> table((size_t)seqs * pitch, -1), used((size_t)seqs, c.ctx);
    std::vector<int32_t> page = iota_i32(blocks);
    for (int b = blocks - 1; b > 0; --b)
        std::swap(page[(size_t)b], page[st_mix32((uint32_t)b + 931u) % (uint32_t)(b + 1)]);
    if (!c.sparse) {
        std::copy_n(page.begin(), pitch, table.begin());
    } else {
        /* QSA contract: 512 selected full pages in logical order, then the last page only
         * if partial. End the source queries above 2051; clip before gathering, never compare
         * against all keys. Vary which pages survive, last-page lengths, and padded rows. */
        for (int r = 0; r < seqs - 1; ++r) {
            const int tail = (r + 1) % bs, last = ctx_blocks - 1 - r;
            const int full_before_last = topk - (tail == 0);
            auto bt = table.begin() + r * pitch;
            int selected = 0;
            for (int b = 0; b < last && selected < full_before_last; ++b)
                if ((b + r) % 5 != 0) bt[selected++] = page[(size_t)b];
            if (selected != full_before_last) {
                ok("TP8 sparse fixture", false, "not enough full pages");
                return 0;
            }
            bt[selected] = page[(size_t)last];
            used[(size_t)r] = topk * bs + tail;
        }
        used.back() = 0;
    }
    std::vector<uint8_t> kv((size_t)blocks * bs * rowb);
    kvq_fill_rows(kv, (int64_t)kv.size(), rowb, hd, 3);  /* varies K and V f16 scales by token */
    std::vector<uint16_t> q(nel);
    const bool long_prefill = c.qlen >= 1024;
    for (size_t i = 0; i < nel; ++i)
        q[i] = st_rand_bf16(7291u + (uint32_t)(long_prefill ? i % (kTp8QueryCycle * width) : i));
    std::vector<float> ref(nel);
    if (long_prefill) {
        tp8_attention_long_ref(c, q, kv, table.data(), ref);
    } else {
        for (int t = 0; t < tokens; ++t) for (int h = 0; h < c.gqa; ++h) {
            const size_t at = ((size_t)t * c.gqa + h) * hd;
            const int s = c.sparse ? t : 0;
            attn_oracle_one(q.data() + at, kv.data(), 1, hd, 1, bs, 0, table.data() + s * pitch,
                            pitch, used[(size_t)s], 1.0f, 1.0f, 1, 0, 1.0f / 16.0f, c.qlen,
                            c.sparse ? 0 : t, ref.data() + at, 3);
        }
    }

    /* Use the full declaration from the missing band for the large prefill. Its real length and
     * page table still come from device operands, as they do on a shorter serving context. */
    auto ps = tp8_attention_params(c, long_prefill ? 256 : seqs, long_prefill ? 262144 : c.ctx);
    const int decode_limit = 64 / c.gqa;
    const char* phase = c.qlen > decode_limit ? "prefill" : "decode";
    const auto name = fmt("attn_%s_h256_gqa%d_bs4_i8", phase, c.gqa);
    const auto label = fmt("TP8 %s q=%d ctx=%d%s", name.c_str(), c.qlen, c.ctx, c.sparse ? " QSA" : "");
    std::printf("  %s\n", label.c_str());
    std::fflush(stdout);
    const RadKernelInfo* row = find(pl, name.c_str());
    if (!row || name != row->name) {
        ok(label.c_str(), false, std::string("selected ") + (row ? row->name : "no row"));
        return 0;
    }
    /* Dense verify uses ragged-style cu_seqlens and scratch declared at the decode band's bound;
     * sparse selection supplies each query's own row and seqused, with no cu or descales. */
    if (!c.sparse && c.qlen <= decode_limit) ps[0].ival = decode_limit;
    void* plain = dalloc(nel * sizeof(uint16_t));
    if (plain) st_memset(plain, 0xff, nel * sizeof(uint16_t));
    std::vector<RadTensor> ts = {
        T(dput(q), RAD_BF16, { tokens, width }), T(dput(kv), RAD_I8, { blocks, 1, bs, rowb }),
        TI32({ seqs, pitch }, table), TI32({ seqs }, used), RadTensor{}, RadTensor{},
        c.sparse ? RadTensor{} : TI32({ 2 }, {0, (int32_t)c.qlen}), T(plain, RAD_BF16, { tokens, width }),
    };
    if (!tp8_attention_launch(row, ts, ps)) return 0;
    const auto output = dget<uint16_t>(plain, nel);
    if (!tp8_attention_close(label + " CPU FP32 softmax", output, ref)) return 0;
    if (!c.sparse) return 1;

    /* Run both fused epilogues on actual QSA inputs. The independent FP32 attention oracle checks
     * the gated BF16 values; the unfused pair additionally checks every emitted code and scale bit. */
    std::vector<uint16_t> qg(nel * 2, h_to_bf16(9.0f)); // poison the unused q columns
    for (size_t i = 0; i < nel; ++i) {
        const float gv = 4.0f * h_bf16(st_rand_bf16(39469u + (uint32_t)i));
        qg[(i / hd) * 2 * hd + hd + i % hd] = h_to_bf16(gv);
        const float sig = h_bf16(h_to_bf16(1.0f / (1.0f + std::exp(-gv))));
        ref[i] = h_bf16(h_to_bf16(sig * h_bf16(h_to_bf16(ref[i]))));
    }
    auto* d_qg = static_cast<uint16_t*>(dput(qg));
    if (!d_qg) { ok(label.c_str(), false, "gate allocation failed"); return 0; }
    auto gate = T(d_qg + hd, RAD_BF16, { tokens, c.gqa, hd });
    gate.stride[0] = 2 * width; gate.stride[1] = 2 * hd;
    const size_t ns = nel / 128;
    int cases = 1;
    for (bool rot : { false, true }) {
        const char* pair_name = rot ? "gate_had_quant_i8g" : "gate_quant_fp8";
        const auto fused_name = fmt("attn_decode_%s_h256_gqa%d_bs4_i8", rot ? "ghq" : "gq", c.gqa);
        const RadKernelInfo* fused = find(pl, fused_name.c_str());
        if (!fused || fused_name != fused->name) {
            ok(fused_name.c_str(), false, std::string("selected ") + (fused ? fused->name : "no row"));
            return cases;
        }
        const RadKernelInfo* pair = find(pl, pair_name);
        const uint32_t dt = rot ? RAD_I8 : RAD_F8E4M3;
        void* out[2] = { dalloc(nel * 2), dalloc(nel * 2) };
        void* codes[2] = { dalloc(nel), dalloc(nel) };
        void* scales[2] = { dalloc(ns * sizeof(float)), dalloc(ns * sizeof(float)) };
        for (int i = 0; i < 2; ++i) {
            if (out[i]) st_memset(out[i], 0xff, nel * 2);
            if (codes[i]) st_memset(codes[i], i ? 0xab : 0xcd, nel);
            if (scales[i]) st_memset(scales[i], 0xff, ns * sizeof(float));
        }
        const int jobs = tokens * c.gqa;
        const std::vector<RadTensor> separate = { gate, T(plain, RAD_BF16, {jobs, hd}),
            T(codes[0], dt, {jobs, hd}), T(scales[0], RAD_F32, {jobs, 2}), T(out[0], RAD_BF16, {jobs, hd}) };
        const std::vector<RadParam> quant = { PI("M", jobs), PI("n", hd), PI("group", 128),
                                              PS("act", "sigmoid"), PS("dtype", "bf16") };
        if (!tp8_attention_launch(pair, separate, quant)) return cases;
        auto together = ts;
        together[7].data = out[1];
        together.push_back(gate);
        together.push_back(T(codes[1], dt, {tokens, width}));
        together.push_back(T(scales[1], RAD_F32, {tokens, width / 128}));
        if (!tp8_attention_launch(fused, together, ps)) return cases;
        const auto got = dget<uint16_t>(out[1], nel);
        if (!tp8_attention_close(fused_name + " QSA CPU FP32 softmax and sigmoid", got, ref)) return cases;
        const auto fused_codes = dget<uint8_t>(codes[1], nel);
        const auto fused_scales = dget<float>(scales[1], ns);
        /* The final sparse query is padding: no values, no codes, and unit scales. */
        const bool padded = std::all_of(got.end() - width, got.end(),
                                        [](uint16_t v) { return (v & 0x7fffu) == 0; }) &&
                            std::all_of(fused_codes.end() - width, fused_codes.end(),
                                        [rot](uint8_t v) { return rot ? v == 0 : (v & 0x7fu) == 0; }) &&
                            std::all_of(fused_scales.end() - width / 128, fused_scales.end(),
                                        [](float s) { return s == 1.0f; });
        const bool match = padded && got == dget<uint16_t>(out[0], nel) &&
                           fused_codes == dget<uint8_t>(codes[0], nel) &&
                           fused_scales == dget<float>(scales[0], ns) &&
                           std::all_of(fused_scales.begin(), fused_scales.end(),
                                       [](float s) { return std::isfinite(s) && s > 0.0f; }) &&
                           std::any_of(fused_codes.begin(), fused_codes.end(), [](uint8_t x) { return x != 0; });
        ok((fused_name + " QSA BF16 output, codes and scales vs unfused pair").c_str(), match);
        if (!match || g_fail) return cases;
        ++cases;
    }
    return cases;
}

static int tp8_attn_case(const Plugin& pl) {
    int n = 0, device = -1;
    if (hip_ck(hipGetDeviceCount(&n), "hipGetDeviceCount", __LINE__) != hipSuccess) return 0;
    for (int d = 0; d < n; ++d) {
        hipDeviceProp_t p{};
        if (hip_ck(hipGetDeviceProperties(&p, d), "hipGetDeviceProperties", __LINE__) != hipSuccess)
            return 0;
        if (st_r2d_arch(p.gcnArchName)) { device = d; break; }
    }
    if (device < 0) { ok("TP8 attention device", false, "no gfx103x device"); return 0; }
    if (st_set_device(device) != hipSuccess) return 0;
    const Tp8Attention tests[] = {
        {3, 100, 1024}, {3, 1, 1025}, {3, 5, 1026}, {3, 6, 1027}, {3, 10, 1028},
        {3, 11, 1025}, {3, 21, 1026}, {3, 22, 1027}, {3, 4096, 4099},
        {3, 4096, 4096}, {3, 4096, 8192}, {3, 4096, 12288}, {3, 4092, 16380}, {3, 1, 3071, true},
        {6, 100, 1024}, {6, 1, 1025}, {6, 5, 1026}, {6, 6, 1027}, {6, 10, 1028},
        {6, 11, 1025}, {6, 1, 3071, true},
    };
    int completed = 0;
    for (const Tp8Attention& c : tests) {
        const int done = tp8_attention_one(pl, c);
        dfree_all();
        if (g_fail || done != (c.sparse ? 3 : 1)) return 0;
        completed += done;
    }
    return completed;
}

