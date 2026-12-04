// ge: Gemma 4 inference engine CLI (Metal).
//   ge run   -m MODEL [-p PROMPT] [-n N] [--raw] [--draft DRAFTER [--spec K] [--spec-fixed]]
//   ge bench -m MODEL [-p 512] [-n 128] [-r 3] [--draft DRAFTER [--spec K] [--spec-fixed]]
//   ge dump  -m MODEL -p PROMPT [-n N] [--raw] [--draft ...]  (JSON: prompt/greedy ids, top-5; see tools/ref.py)
// --draft loads a Gemma 4 MTP assistant; generation then drafts up to K tokens per round (adaptively,
// or exactly K with --spec-fixed) and verifies them in one target pass (greedy, output identical to plain
// decoding up to verify-pass rounding).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "kernels_src.h"
#include "metal_ctx.h"
#include "model.h"
#include "tokenizer.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using namespace ge;

namespace {

struct Args {
  std::string cmd;
  std::string model;
  std::string draft;  // MTP drafter checkpoint (empty = plain decoding)
  std::string prompt = "Write a short poem about the sea.";
  int n = 128;
  int pp = 512;
  int reps = 3;
  int ctx = 8192;
  int depth = 3;  // decode command buffers in flight
  int spec = 7;   // max drafted tokens per speculative round
  bool spec_fixed = false;  // draft exactly `spec` tokens every round
  bool raw = false;
};

[[noreturn]] void usage() {
  std::fprintf(stderr,
               "usage: ge {run|bench|dump} -m MODEL [-p PROMPT|PP] [-n N] [-r REPS] [-c CTX] [--depth D] [--raw]\n"
               "          [--draft DRAFTER] [--spec K] [--spec-fixed] [--prompt TEXT]\n"
               "  MODEL, DRAFTER: a directory with config.json or a cached Hugging Face repo id\n");
  std::exit(2);
}

Args parse_args(int argc, char** argv) {
  if (argc < 2) usage();
  Args a;
  a.cmd = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) usage();
      return argv[++i];
    };
    if (s == "-m") a.model = next();
    else if (s == "-p") {
      std::string v = next();
      if (a.cmd == "bench") a.pp = std::stoi(v);
      else a.prompt = v;
    } else if (s == "-n") a.n = std::stoi(next());
    else if (s == "-r") a.reps = std::stoi(next());
    else if (s == "-c") a.ctx = std::stoi(next());
    else if (s == "--depth") a.depth = std::stoi(next());
    else if (s == "--draft") a.draft = next();
    else if (s == "--spec") a.spec = std::stoi(next());
    else if (s == "--spec-fixed") a.spec_fixed = true;
    else if (s == "--prompt") a.prompt = next();
    else if (s == "--raw") a.raw = true;
    else usage();
  }
  if (a.model.empty()) usage();
  if (a.spec < 1 || a.spec >= Model::kMaxVerify) {
    std::fprintf(stderr, "ge: --spec must be in [1, %d]\n", Model::kMaxVerify - 1);
    std::exit(2);
  }
  return a;
}

std::string resolve_model(const std::string& m) {
  if (fs::exists(fs::path(m) / "config.json")) return m;
  const char* hf_home = std::getenv("HF_HOME");
  const char* home = std::getenv("HOME");
  fs::path hub = hf_home ? fs::path(hf_home) / "hub" : fs::path(home ? home : "") / ".cache/huggingface/hub";
  std::string repo = m;
  for (size_t p = repo.find('/'); p != std::string::npos; p = repo.find('/', p + 2)) repo.replace(p, 1, "--");
  fs::path snaps = hub / ("models--" + repo) / "snapshots";
  if (fs::exists(snaps))
    for (const auto& e : fs::directory_iterator(snaps))
      if (fs::exists(e.path() / "config.json")) return e.path().string();
  std::fprintf(stderr, "ge: model '%s' not found (no config.json)\n", m.c_str());
  std::exit(1);
}

double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

class Engine {
 public:
  Engine(const std::string& dir, int ctx, const std::string& draft_dir = "") : dir_(dir) {
    auto t0 = Clock::now();
    ctx_.init(kKernelSource);
    model_.load(ctx_, dir, ctx);
    if (!draft_dir.empty()) model_.load_drafter(draft_dir);
    ctx_.make_resident();
    auto t1 = Clock::now();
    std::fprintf(stderr, "ge: loaded %s (%d layers, %d-bit, %.2f GB weights%s) in %.2fs on %s\n", dir.c_str(),
                 model_.cfg().layers, model_.cfg().quant_bits, model_.weight_bytes() / 1e9,
                 draft_dir.empty() ? "" : ", MTP drafter", secs(t0, t1), [[ctx_.device name] UTF8String]);
  }

  Model& model() { return model_; }
  MetalCtx& ctx() { return ctx_; }

  // Buffers are hazard-untracked, so consecutive command buffers would otherwise overlap on the
  // GPU. Each one waits for its predecessor's signal: the whole token stream is a strict chain.
  id<MTLCommandBuffer> begin_cb() {
    if (!chain_) chain_ = [ctx_.device newEvent];
    id<MTLCommandBuffer> cb = [ctx_.queue commandBufferWithUnretainedReferences];
    [cb encodeWaitForEvent:chain_ value:chain_val_];
    return cb;
  }
  void end_cb(id<MTLCommandBuffer> cb) {
    [cb encodeSignalEvent:chain_ value:++chain_val_];
    [cb commit];
  }

  // Runs prompt tokens [0, n) through the model in chunks; tokens()[n] receives the first generated token.
  void prefill(const std::vector<int>& toks) {
    int32_t* t = model_.tokens();
    for (size_t i = 0; i < toks.size(); ++i) t[i] = toks[i];
    const int n = int(toks.size());
    id<MTLCommandBuffer> last = nil;
    for (int b = 0; b < n; b += Model::kChunk) {
      const int T = std::min(Model::kChunk, n - b);
      id<MTLCommandBuffer> cb = begin_cb();
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      model_.encode_prefill(enc, b, T, b + T == n);
      [enc endEncoding];
      end_cb(cb);
      last = cb;
    }
    [last waitUntilCompleted];
    check_cb(last);
  }

  // Greedy decode from position `pos` (tokens()[pos] already holds the first generated token).
  // `on_token` returns false to stop. Returns the number of tokens produced (including tokens()[pos]).
  template <class F>
  int decode(int pos, int max_new, int depth, F&& on_token) {
    int produced = 0;
    if (max_new <= 0) return 0;
    ++produced;
    if (!on_token(model_.tokens()[pos])) return produced;
    std::deque<std::pair<id<MTLCommandBuffer>, int>> inflight;
    int next_pos = pos;
    const int last_pos = pos + max_new - 2;  // final step position
    bool stop = false;
    while (!stop) {
      while (!stop && int(inflight.size()) < depth && next_pos <= last_pos && next_pos + 1 < model_.max_ctx()) {
        id<MTLCommandBuffer> cb = begin_cb();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        model_.encode_step(enc, next_pos);
        [enc endEncoding];
        end_cb(cb);
        inflight.emplace_back(cb, next_pos);
        ++next_pos;
      }
      if (inflight.empty()) break;
      auto [cb, p] = inflight.front();
      inflight.pop_front();
      [cb waitUntilCompleted];
      check_cb(cb);
      ++produced;
      if (!on_token(model_.tokens()[p + 1])) stop = true;
    }
    for (auto& [cb, p] : inflight) [cb waitUntilCompleted];
    return produced;
  }

  struct SpecStats {
    int rounds = 0, drafted = 0, accepted = 0;
    double draft_gpu_s = 0, verify_gpu_s = 0, wall_s = 0;
  };

  // Draft length per round: maximizes expected tokens per ms, (1 + sum_{j<=k} a^j) / (verify(k) + k * draft),
  // with a = per-position acceptance (decayed counts of accepted drafts vs. rejections) and costs measured
  // online. Verify of <= 2 rows runs the two-row GEMV; 3..kMaxVerify rows the MMA kernel, flat in rows.
  struct DraftPolicy {
    int kmax;
    bool fixed;
    double acc = 0, rej = 0;                     // decayed counts
    double v_small = 0, v_big = 0, c_draft = 0;  // ms; 0 = not measured yet

    int pick() const {
      if (fixed || v_big == 0) return kmax;  // first round measures the multi-row verify
      const double a = (acc + 1) / (acc + rej + 2);
      const double vs = v_small > 0 ? v_small : v_big / 1.4;
      int best = 1;
      double best_rate = 0, ak = 1, e = 0;
      for (int k = 1; k <= kmax; ++k) {
        ak *= a;
        e += ak;
        const double rate = (1 + e) / ((k + 1 <= 2 ? vs : v_big) + c_draft * k);
        if (rate > best_rate) best_rate = rate, best = k;
      }
      return best;
    }
    void update(int kk, int n, double verify_ms, double draft_ms) {
      acc = 0.9 * acc + n;
      rej = 0.9 * rej + (n < kk ? 1 : 0);
      auto ewma = [](double& s, double x) { s = s > 0 ? 0.8 * s + 0.2 * x : x; };
      ewma(kk + 1 <= 2 ? v_small : v_big, verify_ms);
      if (kk > 0) ewma(c_draft, draft_ms / kk);
    }
  };

  // Greedy speculative decode with the MTP drafter: each round drafts up to k tokens after the pending
  // token, verifies [pending, drafts...] in one target pass, and keeps the longest prefix the target
  // agrees with plus the target's own next token. Same contract as decode().
  template <class F>
  int decode_spec(int pos, int max_new, int k, bool fixed_k, SpecStats& st, F&& on_token) {
    int produced = 0;
    if (max_new <= 0) return 0;
    ++produced;
    int32_t* t = model_.tokens();
    if (!on_token(t[pos])) return produced;
    int p = pos;           // tokens()[p] is pending: generated, not yet in the KV cache
    int hidden_row = -1;   // verify row holding the drafter's input hidden (-1: set by prefill)
    DraftPolicy policy{k, fixed_k};
    while (produced < max_new && p + 1 < model_.max_ctx()) {
      const int kk = std::min({policy.pick(), max_new - produced - 1, model_.max_ctx() - p - 2});
      const auto t0 = Clock::now();
      // Drafting is committed first so the GPU runs it while the verify pass is being encoded.
      id<MTLCommandBuffer> dcb = nil;
      if (kk > 0) {
        dcb = begin_cb();
        id<MTLComputeCommandEncoder> enc = [dcb computeCommandEncoder];
        if (hidden_row >= 0) model_.select_draft_hidden(enc, hidden_row);
        model_.encode_draft(enc, p, kk);
        [enc endEncoding];
        end_cb(dcb);
      }
      id<MTLCommandBuffer> cb = begin_cb();
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      model_.encode_verify(enc, p, kk + 1);
      [enc endEncoding];
      end_cb(cb);
      [cb waitUntilCompleted];
      check_cb(cb);
      const double dms = dcb ? 1e3 * ([dcb GPUEndTime] - [dcb GPUStartTime]) : 0.0;
      const double vms = 1e3 * ([cb GPUEndTime] - [cb GPUStartTime]);
      st.draft_gpu_s += dms / 1e3;
      st.verify_gpu_s += vms / 1e3;
      st.wall_s += secs(t0, Clock::now());
      const int32_t* v = model_.verify_tokens();
      int n = 0;
      while (n < kk && t[p + 1 + n] == v[n]) ++n;
      policy.update(kk, n, vms, dms);
      t[p + 1 + n] = v[n];
      ++st.rounds;
      st.drafted += kk;
      st.accepted += n;
      p += n + 1;
      hidden_row = n;
      for (int i = 0; i <= n; ++i) {
        ++produced;
        if (!on_token(t[p - n + i])) return produced;
        if (produced >= max_new) return produced;
      }
    }
    return produced;
  }

  // decode() or decode_spec(), depending on whether a drafter is loaded.
  template <class F>
  int generate(int pos, int max_new, const Args& a, SpecStats& st, F&& on_token) {
    if (model_.has_drafter()) return decode_spec(pos, max_new, a.spec, a.spec_fixed, st, on_token);
    return decode(pos, max_new, a.depth, on_token);
  }

  bool is_eos(int id) const {
    for (int e : model_.cfg().eos_ids)
      if (id == e) return true;
    return false;
  }

 private:
  static void check_cb(id<MTLCommandBuffer> cb) {
    if ([cb status] == MTLCommandBufferStatusError) {
      std::fprintf(stderr, "ge: GPU error: %s\n", [[[cb error] localizedDescription] UTF8String]);
      std::exit(1);
    }
  }

  std::string dir_;
  MetalCtx ctx_;
  Model model_;
  id<MTLEvent> chain_ = nil;
  uint64_t chain_val_ = 0;
};

std::vector<int> build_prompt(const Tokenizer& tok, const Args& a, int bos) {
  std::string text = a.raw ? a.prompt : "<|turn>user\n" + a.prompt + "<turn|>\n<|turn>model\n";
  std::vector<int> ids = tok.encode(text);
  ids.insert(ids.begin(), bos);
  return ids;
}

void print_spec(const Engine::SpecStats& st) {
  if (st.rounds == 0) return;
  const double r = st.rounds;
  std::fprintf(stderr,
               "ge: speculative: %d rounds, %d/%d drafts accepted (%.1f%%), %.2f tokens/round | per round: "
               "%.2f ms wall, %.2f ms draft GPU, %.2f ms verify GPU\n",
               st.rounds, st.accepted, st.drafted, st.drafted ? 100.0 * st.accepted / st.drafted : 0.0,
               (st.accepted + r) / r, 1e3 * st.wall_s / r, 1e3 * st.draft_gpu_s / r, 1e3 * st.verify_gpu_s / r);
}

int cmd_run(const Args& a) {
  const std::string dir = resolve_model(a.model);
  Tokenizer tok;
  tok.load(dir + "/tokenizer.json");
  Engine eng(dir, a.ctx, a.draft.empty() ? "" : resolve_model(a.draft));
  std::vector<int> ids = build_prompt(tok, a, eng.model().cfg().bos_id);
  auto t0 = Clock::now();
  eng.prefill(ids);
  auto t1 = Clock::now();
  int count = 0;
  Engine::SpecStats st;
  const int produced = eng.generate(int(ids.size()), a.n, a, st, [&](int id) {
    if (eng.is_eos(id)) return false;
    std::string s = tok.decode(id);
    std::fwrite(s.data(), 1, s.size(), stdout);
    std::fflush(stdout);
    return ++count < a.n;
  });
  auto t2 = Clock::now();
  std::printf("\n");
  std::fprintf(stderr, "ge: prompt %zu tok in %.3fs (%.1f tok/s) | gen %d tok in %.3fs (%.2f tok/s)\n", ids.size(),
               secs(t0, t1), ids.size() / secs(t0, t1), produced, secs(t1, t2), (produced - 1) / secs(t1, t2));
  print_spec(st);
  return 0;
}

// pp: random prompt tokens. tg @ dPP: generation after that prompt. tg: generation from a fresh context:
// BOS only (llama-bench tg), or with a drafter the chat prompt (--prompt) so drafts see real text.
int cmd_bench(const Args& a) {
  const std::string dir = resolve_model(a.model);
  Engine eng(dir, std::max(a.ctx, a.pp + a.n + 8), a.draft.empty() ? "" : resolve_model(a.draft));
  std::mt19937 rng(1234);
  std::uniform_int_distribution<int> dist(1000, 200000);
  std::vector<int> prompt(a.pp);
  for (int& t : prompt) t = dist(rng);
  std::vector<int> tg_prompt = {eng.model().cfg().bos_id};
  if (eng.model().has_drafter()) {
    Tokenizer tok;
    tok.load(dir + "/tokenizer.json");
    tg_prompt = build_prompt(tok, a, eng.model().cfg().bos_id);
  }

  // Warm-up: compile pipelines and fault in weights.
  Engine::SpecStats warm, st_ctx, st_tg;
  eng.prefill({eng.model().cfg().bos_id});
  eng.generate(1, 8, a, warm, [](int) { return true; });

  std::vector<double> pp_rates, tg_rates, tg_ctx_rates;
  for (int r = 0; r < a.reps; ++r) {
    auto t0 = Clock::now();
    eng.prefill(prompt);
    auto t1 = Clock::now();
    pp_rates.push_back(a.pp / secs(t0, t1));

    auto t2 = Clock::now();
    int got = eng.generate(a.pp, a.n + 1, a, st_ctx, [](int) { return true; });
    auto t3 = Clock::now();
    tg_ctx_rates.push_back((got - 1) / secs(t2, t3));

    eng.prefill(tg_prompt);
    auto t4 = Clock::now();
    got = eng.generate(int(tg_prompt.size()), a.n + 1, a, st_tg, [](int) { return true; });
    auto t5 = Clock::now();
    tg_rates.push_back((got - 1) / secs(t4, t5));
  }
  auto stat = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double mean = 0;
    for (double x : v) mean += x;
    mean /= v.size();
    double var = 0;
    for (double x : v) var += (x - mean) * (x - mean);
    return std::make_pair(mean, std::sqrt(var / v.size()));
  };
  auto [ppm, pps] = stat(pp_rates);
  auto [tgm, tgs] = stat(tg_rates);
  auto [tcm, tcs] = stat(tg_ctx_rates);
  std::printf("| model | test | t/s |\n|---|---|---|\n");
  std::printf("| %s | pp%d | %.2f ± %.2f |\n", fs::path(dir).filename().c_str(), a.pp, ppm, pps);
  std::printf("| %s | tg%d | %.2f ± %.2f |\n", fs::path(dir).filename().c_str(), a.n, tgm, tgs);
  std::printf("| %s | tg%d @ d%d | %.2f ± %.2f |\n", fs::path(dir).filename().c_str(), a.n, a.pp, tcm, tcs);
  if (eng.model().has_drafter()) {
    std::fprintf(stderr, "tg @ d%d: ", a.pp);
    print_spec(st_ctx);
    std::fprintf(stderr, "tg (chat prompt): ");
    print_spec(st_tg);
  }
  return 0;
}

int cmd_dump(const Args& a) {
  const std::string dir = resolve_model(a.model);
  Tokenizer tok;
  tok.load(dir + "/tokenizer.json");
  Engine eng(dir, a.ctx, a.draft.empty() ? "" : resolve_model(a.draft));
  std::vector<int> ids = build_prompt(tok, a, eng.model().cfg().bos_id);
  eng.prefill(ids);

  // Top-5 softcapped logits at the first generated position.
  const Gemma4Config& c = eng.model().cfg();
  const float* lg = eng.model().logits();
  std::vector<int> order(c.vocab);
  for (int i = 0; i < c.vocab; ++i) order[i] = i;
  std::partial_sort(order.begin(), order.begin() + 5, order.end(), [&](int x, int y) { return lg[x] > lg[y]; });
  auto cap = [&](float v) { return c.softcap > 0 ? std::tanh(v / c.softcap) * c.softcap : v; };
  float top_v[5];
  for (int i = 0; i < 5; ++i) top_v[i] = cap(lg[order[i]]);  // decode below overwrites logits

  std::vector<int> gen;
  Engine::SpecStats st;
  eng.generate(int(ids.size()), a.n, a, st, [&](int id) {
    gen.push_back(id);
    return true;
  });
  print_spec(st);
  std::printf("{\"prompt\": [");
  for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? ", " : "", ids[i]);
  std::printf("], \"generated\": [");
  for (size_t i = 0; i < gen.size(); ++i) std::printf("%s%d", i ? ", " : "", gen[i]);
  std::printf("], \"top5\": [");
  for (int i = 0; i < 5; ++i) std::printf("%s[%d, %.5f]", i ? ", " : "", order[i], top_v[i]);
  std::printf("]}\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    Args a = parse_args(argc, argv);
    try {
      if (a.cmd == "run") return cmd_run(a);
      if (a.cmd == "bench") return cmd_bench(a);
      if (a.cmd == "dump") return cmd_dump(a);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "ge: %s\n", e.what());
      return 1;
    }
    usage();
  }
}
