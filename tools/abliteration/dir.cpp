// [Claude] 2026-12-04: extracts the mean residual stream (l_last-N, averaged over the hc streams) at the last prompt token,
// for two prompt sets (harmful / harmless) -> per-layer means, used for the refusal direction (Qwen4 abliteration).
// Usage: dir MODEL PREF.txt SUF.txt A.txt B.txt OUT.bin [ngl]   (one prompt per line; PREF/SUF = chat template around the prompt)
// Build against llama.cpp (links libllama); the prompt sets are not included.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
struct st { int n_layer, n_embd; std::vector<float> acc; bool on = false; };
static bool cb(ggml_tensor * t, bool ask, void * ud) {
    st * s = (st *) ud;
    if (strncmp(t->name, "l_last-", 7) != 0) return false;
    if (ask) return true;
    int il = atoi(t->name + 7);
    if (il < 0 || il >= s->n_layer || !s->on) return true;
    int64_t ne0 = t->ne[0], ne1 = t->ne[1], ne2 = t->ne[2];
    if (ne0 != s->n_embd) { fprintf(stderr, "unexpected shape %s %lld %lld %lld\n", t->name, (long long) ne0, (long long) ne1, (long long) ne2); return true; }
    std::vector<float> buf(ne0 * ne1);
    size_t off = (size_t) t->nb[2] * (ne2 - 1);
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    ggml_backend_tensor_get(t, buf.data(), off, buf.size() * sizeof(float));
    for (int64_t h = 0; h < ne1; ++h) for (int64_t i = 0; i < ne0; ++i) s->acc[(size_t) il * ne0 + i] += buf[h * ne0 + i] / ne1;
    return true;
}
static std::string rd(const char * p) { std::ifstream f(p); std::stringstream b; b << f.rdbuf(); return b.str(); }
static std::vector<std::string> lines(const char * p) { std::vector<std::string> v; std::ifstream f(p); std::string l; while (std::getline(f, l)) if (!l.empty()) v.push_back(l); return v; }
int main(int argc, char ** argv) {
    if (argc < 7) { fprintf(stderr, "dir MODEL PREF SUF A B OUT [ngl]\n"); return 1; }
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = argc > 7 ? atoi(argv[7]) : 999;
    llama_model * m = llama_model_load_from_file(argv[1], mp); if (!m) return 1;
    st s; s.n_layer = llama_model_n_layer(m); s.n_embd = llama_model_n_embd(m);
    auto cp = llama_context_default_params(); cp.n_ctx = 2048; cp.n_batch = 2048; cp.n_ubatch = 2048; cp.cb_eval = cb; cp.cb_eval_user_data = &s;
    llama_context * c = llama_init_from_model(m, cp); if (!c) return 1;
    const llama_vocab * v = llama_model_get_vocab(m);
    std::string pre = rd(argv[2]), suf = rd(argv[3]);
    FILE * o = fopen(argv[6], "wb"); int hdr[3] = { s.n_layer, s.n_embd, 2 }; fwrite(hdr, sizeof(int), 3, o);
    for (int set = 0; set < 2; ++set) {
        auto P = lines(argv[4 + set]);
        s.acc.assign((size_t) s.n_layer * s.n_embd, 0.0f);
        int n = 0;
        for (auto & p : P) {
            std::string txt = pre + p + suf;
            std::vector<llama_token> tk(txt.size() + 16);
            int nt = llama_tokenize(v, txt.c_str(), txt.size(), tk.data(), tk.size(), false, true); if (nt <= 0) continue; tk.resize(nt);
            llama_memory_clear(llama_get_memory(c), true);
            s.on = true;
            if (llama_decode(c, llama_batch_get_one(tk.data(), tk.size()))) { fprintf(stderr, "decode failed\n"); s.on = false; continue; }
            s.on = false; ++n;
            if (n % 32 == 0) fprintf(stderr, "set %d: %d/%zu\n", set, n, P.size());
        }
        for (auto & x : s.acc) x /= n;
        fwrite(&n, sizeof(int), 1, o); fwrite(s.acc.data(), sizeof(float), s.acc.size(), o);
        fprintf(stderr, "set %d done: %d prompts\n", set, n);
    }
    fclose(o); llama_free(c); llama_model_free(m); return 0;
}
