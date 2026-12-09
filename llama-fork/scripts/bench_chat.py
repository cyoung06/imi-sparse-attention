#!/usr/bin/env python3
# Chat benchmark: N concurrent sessions, each a multi-turn conversation with streaming; reports TTFT, per-session
# decode speed and aggregate throughput.
import json, sys, threading, time, urllib.request, statistics as st

URL = "http://127.0.0.1:8080/v1/chat/completions"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 32
TURNS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
MAXT = int(sys.argv[3]) if len(sys.argv) > 3 else 400
THINK = (sys.argv[4] == "think") if len(sys.argv) > 4 else False

TOPICS = ["how a CPU cache works", "the causes of World War I", "how to make sourdough bread", "black holes",
          "the rules of chess", "how vaccines train the immune system", "the history of the Roman Empire",
          "how public-key cryptography works", "photosynthesis", "how to learn a new language as an adult",
          "the stock market", "plate tectonics", "how neural networks learn", "the French Revolution",
          "how airplanes fly", "climate change", "the human heart", "quantum entanglement", "how to train for a marathon",
          "the Silk Road", "how compilers work", "volcanoes", "the theory of evolution", "how GPS works",
          "jazz music history", "the water cycle", "how databases index data", "ancient Egypt", "how batteries work",
          "game theory", "the Renaissance", "how the internet routes packets"]
FOLLOWUPS = ["Can you go deeper into the most important part?", "Give me a concrete example.",
             "What do people usually get wrong about this?", "Summarize everything so far in a few bullet points."]

lock = threading.Lock()
rec = []  # (session, turn, prompt_n, cache_n, ttft, gen_tokens, gen_time)

def turn(messages):
    body = {"model": "qwen3.8-27b", "messages": messages, "stream": True, "max_tokens": MAXT, "temperature": 0.7,
            "chat_template_kwargs": {"enable_thinking": THINK}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); tfirst = None; text = []; timings = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ch = json.loads(line[5:])
            timings = ch.get("timings", timings)
            for c in ch.get("choices", []):
                d = c.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece and tfirst is None:
                    tfirst = time.time()
                text.append(d.get("content") or "")
    t1 = time.time()
    return "".join(text), t0, tfirst or t1, t1, timings or {}

def session(i):
    msgs = [{"role": "user", "content": f"Explain {TOPICS[i % len(TOPICS)]}."}]
    for k in range(TURNS):
        text, t0, tf, t1, tm = turn(msgs)
        n = tm.get("predicted_n", 0)
        with lock:
            rec.append((i, k, tm.get("prompt_n", 0), tm.get("cache_n", 0), tf - t0, n, t1 - tf, t0, t1))
        msgs.append({"role": "assistant", "content": text})
        msgs.append({"role": "user", "content": FOLLOWUPS[k % len(FOLLOWUPS)]})

T0 = time.time()
th = [threading.Thread(target=session, args=(i,)) for i in range(N)]
for t in th: t.start()
for t in th: t.join()
T = time.time() - T0

gen = sum(r[5] for r in rec); prompt = sum(r[2] for r in rec); cached = sum(r[3] for r in rec)
ttft = [r[4] for r in rec]; spd = [r[5] / r[6] for r in rec if r[6] > 0 and r[5] > 1]
p = lambda xs, q: sorted(xs)[min(len(xs) - 1, int(q * len(xs)))]
print(f"{N} sessions x {TURNS} turns, max {MAXT} tok/reply, thinking {'on' if THINK else 'off'}: {len(rec)} replies in {T:.1f}s")
print(f"  generated {gen} tok -> aggregate {gen / T:.1f} tok/s; prompt {prompt} new tok processed + {cached} served from cache")
print(f"  per-session speed while streaming: median {st.median(spd):.1f} tok/s (p10 {p(spd, .1):.1f}, p90 {p(spd, .9):.1f})")
print(f"  time to first token: median {st.median(ttft) * 1000:.0f} ms, p90 {p(ttft, .9) * 1000:.0f} ms, max {max(ttft) * 1000:.0f} ms")
print(f"  avg reply {gen / len(rec):.0f} tok; final context per session ~{max(r[2] + r[3] + r[5] for r in rec)} tok")
