"""Dependency-free inference throughput benchmark."""
from time import perf_counter


def benchmark_inference(model, prompt, steps=100, warmup=5):
    """Measure deterministic incremental inference without sampling or weight updates.

    The KV memory estimate covers cached float values and list references only;
    it does not represent total Python process memory.
    """
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("Benchmark prompt must not be empty")
    if type(steps) is not int or steps < 1 or type(warmup) is not int or warmup < 0:
        raise ValueError("steps must be positive and warmup must be non-negative")
    prompt_tokens = model.tokenizer.encode(prompt)
    if not prompt_tokens:
        raise ValueError("Benchmark prompt produced no tokens")
    seed = prompt_tokens[-model.context:]

    def run(count):
        current = list(seed)
        if model.architecture == "modern":
            cache = model.new_cache()
            cache.prefill(current)
            for index in range(count):
                cache.append(prompt_tokens[index % len(prompt_tokens)], check_weights=False)
        else:
            for index in range(count):
                model.forward(current[-model.context:])
                current.append(prompt_tokens[index % len(prompt_tokens)])

    if warmup:
        run(warmup)
    started = perf_counter()
    run(steps)
    elapsed = max(perf_counter() - started, 1e-12)
    cache_values = (
        model.layers * model.context * 2 * model.hidden * model.kv_heads // model.heads
        if model.architecture == "modern" else 0
    )
    return {
        "mode": "kv-cache" if model.architecture == "modern" else "sliding-window",
        "prompt_tokens": len(prompt_tokens),
        "measured_tokens": steps,
        "warmup_tokens": warmup,
        "seconds": elapsed,
        "tokens_per_second": steps / elapsed,
        "estimated_kv_cache_bytes": cache_values * 32,
    }
