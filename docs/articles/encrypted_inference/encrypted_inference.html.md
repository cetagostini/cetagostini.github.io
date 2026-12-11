# Can AI Keep a Secret? How Encrypted LLM Inference Protects Your Prompts

> Can a provider answer a private question without seeing it? Follow a coding agent’s file read through two servers and measure the cost of keeping prompts private.

By Carlos Trujillo · 2026-12-11

Source: https://cetagostini.github.io/articles/encrypted_inference/encrypted_inference.html

# Introduction

Ask an AI assistant to check a contract, explain a medical bill or find a bug. The answer may save an hour. But **who else got to read the file?**

Take a question with an answer anyone can check. Which version of Python does a project need? A coding agent opens `environment.yml`, reads a few lines and answers “3.11.” The answer fits in four characters. The file can reveal every private package the team depends on.

With a conventional hosted language model, the connection protects the file on the way to the service. The service can read it during inference. A promise to exclude the file from training answers a different question. Even perfect compliance with that promise leaves a copy in memory while the model works.

Can a server do useful work on a question it cannot read? Fully homomorphic encryption (FHE) lets one server compute on ciphertext under cryptographic hardness assumptions. The experiment here trades that design for **two workers that must never pool their data**. Each gets a random share of a calculation. The client needs both results.

On one Apple M3 Max, a custom Metal kernel made those calculations fast enough for a coding agent. Then a file read exposed a cost that a GPU benchmark misses: a small model needed **113 network rounds per token** in the client-assisted design. Moving the work off the laptop shifted that bill to the link between workers.

# Quick summary

This article walks you through:

- **Trust:** what a model operator can learn without ever training on a conversation.
- **Arithmetic:** how two workers can multiply a private vector by public weights.
- **A local experiment:** run Qwen3 from a folder, change the random masks and check every next-token score.
- **The agent test:** follow a real file read from the prompt to the reply, then count the bytes.

# Theoretical lens

A research question can be sensitive long before it has an answer. Suppose a team asks how to distill a competitor to a popular model. The sequence of questions can disclose the research agenda, the budget and the point where the team got stuck. The answers may be public knowledge. The reading list is private.

A provider can decide which requests to serve, which models to retire and what records to keep. For example, [OpenAI’s API policy](https://platform.openai.com/docs/guides/your-data) distinguishes training from abuse monitoring. By default, the latter can retain prompts, responses and derived metadata for up to 30 days, subject to exceptions. No breach of contract is necessary for these distinctions to matter.

Open weights give a team a choice of operators. Open-source tools make it possible to inspect what leaves the machine. Neither changes what the model learned to answer or refuse. **Control over the model and confidentiality of the request are separate goals.**

The lens here is a *threat model*. Give one curious worker all the weights and a record of every message it receives. Assume it follows the protocol. What evidence in that record distinguishes one prompt from another of the same shape?

# One file, two workers

If the model fits on a trusted laptop, run it there. That is the simplest answer for this particular file. The reason to put two workers on the same laptop is experimental: it separates the cost of the arithmetic from the cost of moving data. It cannot establish independence between operators.

For a different bargain, consider [Belfort’s Bel-0 measurements](https://bel.belfortlabs.com/about/appendix). Its Llama 3.1 8B system generated 1.7 tokens per second on eight B200 GPUs. Belfort reports about [45 GB of evaluation keys per secret key](https://bel.belfortlabs.com/about/limitations). Those keys let the server evaluate encrypted operations without the decryption key. The public preview shares a test key, so it is unsuitable for private inputs.

The smaller models below use *additive secret sharing*, a building block of secure two-party computation (2PC). There are no FHE ciphertexts to refresh by bootstrapping. In exchange, the protocol needs a second operator and a way to handle operations that do not distribute over addition. The speeds answer different questions.

## Two noisy images recover a secret

Start with an image instead of a sentence. Each tile holds one bit. A raised green tile means one. A flat tile means zero. The client picks a random bit for A, then sets B so the pair adds up to the original bit modulo two.

<img src="images/shares.png" width="1800" height="608" alt="Two random tile patterns sum modulo two to reveal a padlock." />

Share A

Share B

Client sum New mask View angle

Select a tile or use the arrow keys to inspect the same position on all three boards. Change the mask to split the image again.

Two ones give zero, just like two zeros. Only a mismatch raises a tile on the last board. Each new mask changes the two shares, but their sum always draws the same lock.

## A share is not a scrambled word

Replacing each token with a fixed alias preserves repetition. Rotating every embedding by the same orthogonal matrix preserves inner products. Both transformations leave useful clues about the original text.

Try a clock with 16 positions instead. The secret is 5. Pick a position at random, say 13. Give worker A the number 13 and worker B the number 8. Adding them gives 21, which lands on 5 after one lap.

What could B infer from 8? If the secret were 2, A would hold 10. If it were 12, A would hold 4. Every possible secret has exactly one compatible value of A, and each value was equally likely.

Try it in plain Python, without a model or a GPU. Fix the number B sees and enumerate all possible secrets.

``` sourceCode
observed_b = 8
possible_a = [(secret - observed_b) % 16 for secret in range(16)]
print(f"Compatible values for A: {sorted(possible_a)}")
```

    Compatible values for A: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

For the GPU, the clock has Q=2^{24} positions. The client rounds an activation vector to integers x_q and keeps the scale. For each coordinate it chooses a fresh independent uniform mask r:

a=r,\qquad b=(x_q-r)\bmod Q.

For any fixed input, either share alone has the same uniform distribution. Reuse a mask and that property fails across messages: subtracting the two B shares cancels the mask. The proof assumes ideal randomness. The runnable example draws fresh bytes from the operating system.

What can a worker do with a share? Given a public integer weight matrix W, it can compute its part of a projection:

aW^\top+bW^\top \equiv x_q W^\top \pmod Q.

The client adds the returns, interprets the sign and restores the scale. But try the same trick with a square. Adding a^2 and b^2 loses the cross term 2ab. Even this small change in the calculation forces a choice about who talks to whom.

<figure class="quarto-float quarto-float-fig figure">
<img src="images/routes.svg" class="img-fluid figure-img" style="width:100.0%" alt="Two routes: the client handles nonlinear operations in the first; workers A and B exchange messages directly in the second." />
<figcaption>Figure 1: The first design returns intermediate values to the client. The second keeps the client out of the model loop by adding exchanges between workers.</figcaption>
</figure>

# Getting started

The protocol needs integer arithmetic, not a particular chip. A CPU implementation can use unsigned integers. A CUDA implementation can map the same partial sums to a warp. The code below uses Metal, so the kernel and its launch code are specific to Apple hardware.

The test machine has an [Apple M3 Max](https://support.apple.com/en-us/117737), a 16-core CPU, a 40-core GPU and 128 GB of unified memory. Apple rates this configuration at 400 GB/s of memory bandwidth. That is a hardware specification, not a measured transfer rate for the experiment.

<figure class="quarto-float quarto-float-fig figure">
<img src="images/silicon.png" class="img-fluid figure-img" style="width:100.0%" alt="Isometric view of the CPU and GPU on a central die, connected by fine traces to beige unified memory packages on either side." />
<figcaption>Figure 2: In this schematic, the cream CPU cores and green GPU array use the same memory pool. One administrator still controls both workers.</figcaption>
</figure>

Python on the CPU coordinates the run. [MLX](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html) lets the CPU and GPU use the same underlying array storage. Metal runs the integer dot products on the GPU, not the Neural Engine. A common memory pool saves transfers between devices. It cannot save a round trip to a remote server.

## Keep the weights outside the site

The executable cells below run a compact version of the first design in <a href="#fig-routes" class="quarto-xref">Figure 1</a>. They need only the original [Qwen3-0.6B checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B), not a 4-bit conversion. The agent measurements later in the article come from separate experiments.

On an Apple Silicon Mac with Metal, use the [article source and environment](https://github.com/cetagostini/cetagostini.github.io/tree/main/articles/encrypted_inference). Run these commands from that directory with Conda and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) installed. Skip the download if the folder already contains the checkpoint and tokenizer.

``` sourceCode
conda env create -f environment.yml
conda activate encrypted_inference
python -m ipykernel install --user --name encrypted_inference
export QWEN_DIR="$HOME/Models/Qwen3-0.6B"
hf download Qwen/Qwen3-0.6B --local-dir "$QWEN_DIR" \
  --revision c1899de289a04d12100db370d81485cdf75e47ca
```

Start the notebook from that shell or set `QWEN_DIR` to an existing local snapshot. Run the Python cells in order. The loader checks the folder before calling MLX and disables Hub access. No weights travel with the article.

Code

``` sourceCode
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import mlx.core as mx
import numpy as np
from mlx_lm import load
```

``` sourceCode
folder = Path(os.environ.get("QWEN_DIR", "~/Models/Qwen3-0.6B")).expanduser()
for filename in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
    if not (folder / filename).is_file():
        raise FileNotFoundError(f"Missing {filename}. Set QWEN_DIR to the local Qwen3-0.6B folder.")

model, tokenizer = load(str(folder.resolve()))
print(f"{len(model.layers)} blocks on {mx.default_device()}")
```

    28 blocks on Device(gpu, 0)

# Five small products or one Metal kernel?

The first experiment used [SmolLM2-135M-Instruct](https://huggingface.co/mlx-community/SmolLM2-135M-Instruct). The prompt was “Hello, how are you?” The nearest vocabulary entries to one worker’s input shares decoded as `P asby Germany v M`. Both the ordinary and split runs answered “I’m doing great! How can I help you today?”

The odd string proves little. The interesting result came from asking for a fact about space. The ordinary model said that stars “shine like diamonds” and the split model omitted “like diamonds” from the sentence.

**Exact cancellation of the masks does not undo quantization.** A small change in the scores can change the next word and everything after it.

## The low bits carry the answer

A `float32` can represent every integer up to 2^{24} exactly. A single share fits. Its product with a weight may not. If rounding discards the low bits before the two workers finish, addition cannot recover them.

The first implementation split each share into five base-32 digits. Why five? Each digit is at most 31. With up to 4,096 terms and weights of magnitude at most 127, the largest possible absolute sum for one digit is

4096\times31\times127=16{,}125{,}952 \< 2^{24}.

With that bound, full single-precision accumulation gives an exact `float32` dot product per digit. Shift the five answers back into place and add them as integers. It works, but the GPU now has five products to compute.

## Let the hardware wrap

Metal supports unsigned 32-bit arithmetic. A counter that wraps at 2^{32} preserves the low 24 bits because 2^{24} divides 2^{32}. One mask after the sum suffices. Pass `0xFFFFFF` to keep 24 bits or `0xFFFFFFFF` to keep all 32.

This [custom MLX kernel](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html) assigns one group of 32 lanes to each dot product. Each lane reads four coordinates at a time. The cast through `int4` preserves the sign of each 8-bit weight before unsigned arithmetic starts.

``` sourceCode
ring_dot = mx.fast.metal_kernel(
    name="share_projection",
    input_names=["x", "w", "low_bits"],
    output_names=["out"],
    source="""
        uint lane = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        uint token = thread_position_in_grid.z;
        uint width = x_shape[1];
        auto xs = reinterpret_cast<const device uint4*>(x + token * width);
        auto ws = reinterpret_cast<const device char4*>(w + row * width);
        uint acc = 0u;
        for (uint j = lane; j < width / 4; j += 32) {
            uint4 v = xs[j];
            uint4 k = uint4(int4(ws[j]));
            acc += v.x*k.x + v.y*k.y + v.z*k.z + v.w*k.w;
        }
        uint total = simd_sum(acc) & low_bits;
        if (lane == 0) out[token * w_shape[0] + row] = total;
    """,
)
```

The worker receives just one share and the public weights. The client keeps the scale and the other share out of that call.

Code

``` sourceCode
def worker(share, weights, mask):
    rows, width = weights.shape
    assert width == share.shape[-1] and width % 4 == 0
    tokens = share.reshape(-1, width)
    result, = ring_dot(
        inputs=[tokens, weights, mask],
        grid=(32, rows, tokens.shape[0]),
        threadgroup=(32, 1, 1),
        output_shapes=[(tokens.shape[0], rows)],
        output_dtypes=[mx.uint32],
    )
    return result.reshape(*share.shape[:-1], rows)
```

``` sourceCode
def split_product(xq, weights, bits):
    assert bits in (24, 32)
    mask = mx.array((1 << bits) - 1, dtype=mx.uint32)
    raw = np.frombuffer(os.urandom(4 * xq.size), dtype=np.uint32)
    a = mx.array(raw).reshape(xq.shape) & mask
    b = (xq.astype(mx.uint32) - a) & mask
    residue = (worker(a, weights, mask) + worker(b, weights, mask)) & mask
    signed = residue.view(mx.int32)
    if bits == 32:
        return signed
    return mx.where(signed >= 1 << 23, signed - (1 << 24), signed)
```

There is a second kind of overflow. A result of 2^{23} looks exactly like -2^{23} on the 24-bit clock. The original notebook allowed activation magnitudes of 512. That does not guarantee a signed dot product fits.

First, limit each activation to 20 and each weight to 127. The widest Qwen3 projection has 3,072 inputs, so even the worst case fits:

3072\times20\times127=7{,}802{,}880 \< 2^{23}.

That costs precision. A 32-bit clock can accommodate 3072\times512\times127=199{,}753{,}728. Test both settings before asking what they do to the model. The two rows below force both extremes and a cancellation.

``` sourceCode
limits = {24: 20, 32: 512}
w = np.full((2, 3072), 127, dtype=np.int8)
w[1] *= -1
for bits, limit in limits.items():
    x = np.full((2, 3072), limit, dtype=np.int32)
    x[1, 1::2] *= -1
    expected = x.astype(np.int64) @ w.T
    actual = split_product(mx.array(x), mx.array(w), bits)
    np.testing.assert_array_equal(np.asarray(actual), expected)
    print(f"{bits} bits: {expected.min():,} to {expected.max():,}")
```

    24 bits: -7,802,880 to 7,802,880
    32 bits: -199,753,728 to 199,753,728

## Change the masks, keep the scores

Now try a single next-token prediction through all 28 blocks. Save the original scores before replacing the projections. The local client still handles embeddings, normalization, attention, the SiLU gate and token selection. The final vocabulary projection uses the same weights as the input embedding.

``` sourceCode
prompt = "The capital of France is"
ids = mx.array([tokenizer.encode(prompt)])
original = model(ids)[0, -1]
mx.eval(original)
```

Each weight row has its own scale. Each token gets a fresh activation scale and fresh masks for every projection. This teaching version keeps both workers in **one process**. It sends nothing over the network.

Code

``` sourceCode
def quantize(values, limit):
    values = values.astype(mx.float32)
    peak = mx.max(mx.abs(values), axis=-1, keepdims=True)
    scale = mx.maximum(peak, 1e-8) / limit
    return mx.round(values / scale), scale


def projection(weight):
    assert weight.shape[1] <= 3072
    rounded, scale = quantize(weight, 127)
    packed = rounded.astype(mx.int8)
    mx.eval(packed, scale)

    def apply(hidden):
        values, step = quantize(hidden, limits[bits])
        dots = split_product(values.astype(mx.int32), packed, bits)
        return (dots.astype(mx.float32) * step * scale.T).astype(hidden.dtype)

    return apply


for block in model.layers:
    for module, names in (
        (block.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
        (block.mlp, ("gate_proj", "up_proj", "down_proj")),
    ):
        for name in names:
            setattr(module, name, projection(getattr(module, name).weight))

head = projection(model.model.embed_tokens.weight)
```

``` sourceCode
def next_scores():
    hidden = model.model(ids)
    return head(hidden[:, -1, :])[0].astype(mx.float32)


def winner(scores):
    return tokenizer.decode([mx.argmax(scores).item()])


print(f"Original next token: {winner(original)!r}")
for bits in limits:
    first = next_scores()
    second = next_scores()
    mx.eval(first, second)
    assert mx.array_equal(first, second).item()
    print(f"{bits} bits: {first.size:,} identical scores, next token {winner(first)!r}")
```

    Original next token: ' Paris'
    24 bits: 151,936 identical scores, next token ' '
    32 bits: 151,936 identical scores, next token ' Paris'

Look closely at the quotes. With the conservative 24-bit settings, the first token was a **space**. With the wider range, the model chose `Paris`, just like the original. Both runs passed the check.

Why? The assertion compares two sets of masks at the same precision. It tests cancellation across the model. The change in the activation scale affects the prediction even when the masks cancel perfectly. A single token cannot establish which model gives better answers.

# A file read takes two model calls

The full experiment connected the `pi` coding agent to a local OpenAI-compatible proxy on port `8787`. The proxy held the chat history. Two HTTP workers on ports `8788` and `8789` handled projections. The only permitted tool was `read`.

> “Call the read tool on environment.yml and tell me the conda environment name and python version.”

The first call requested a file. The agent opened it on the laptop. For the second call, the proxy included the file in the conversation, computed embeddings locally and split the new activations. Opening a file locally does not, by itself, keep its contents local.

Inspect three views of the same HTTP run. The worker excerpts come from choosing the largest entry in each worker’s logit share. The proxy combines the numeric arrays **before** choosing a token. It never joins the two strings.

- <span id="tabset-1-1-tab" class="nav-link active" bs-toggle="tab" bs-target="#tabset-1-1" role="tab" aria-controls="tabset-1-1" aria-selected="true">Worker A</span>
- <span id="tabset-1-2-tab" class="nav-link" bs-toggle="tab" bs-target="#tabset-1-2" role="tab" aria-controls="tabset-1-2" aria-selected="false">Worker B</span>
- <span id="tabset-1-3-tab" class="nav-link" bs-toggle="tab" bs-target="#tabset-1-3" role="tab" aria-controls="tabset-1-3" aria-selected="false">Local agent</span>

Tool request, first characters:

``` text
市场 aşkGRAYqualified癃_cmprades:a十三条t
```

After the file read:

``` text
_bug铷就被 nonselerurat indu－ Socialis
```

Tool request, first characters:

``` text
ﻡ firma☪plus speedPoorTEMPLATE핸_APP
```

After the file read:

``` text
alienльн Буд�想去pet outras Length副教
```

Tool request, formatted for readability:

``` sourceCode
{"name": "read", "arguments": {"path": "environment.yml"}}
```

After the file read:

> The conda environment name is **eu-project**, and the Python version is **3.11**.

That answer describes the original experiment’s file, not the environment for this article. The useful test is whether the agent chose the correct tool, produced valid arguments and used the returned text.

## A fast GPU still waits for the proxy

The table reports one saved Qwen3-0.6B greeting run on the M3 Max with MLX 0.31.2 and `pi` 1.7.0. The first pair used a direct Python prompt. The agent added instructions to the second pair. Rates include prompt processing. The proxy timers exclude the time to start `pi`.

| Execution path                       | Tokens | Time (s) |  Tok/s |
|:-------------------------------------|-------:|---------:|-------:|
| Ordinary MLX                         |     20 |    0.126 | 158.60 |
| Metal, both shares in process        |     20 |    0.378 |  52.90 |
| Metal, two worker processes over TCP |     19 |    2.330 |   8.15 |
| Five digits, HTTP workers            |     19 |    7.021 |   2.71 |

The Metal workers kept weights in `int8` instead of `float32`. The worker startup log showed 569 MiB of active MLX memory per process. That counter excludes other process memory. Persistent sockets with `TCP_NODELAY` carried the shares, but a faster socket cannot remove a dependency between layers.

Count the exchanges in the networked implementation. Each block groups queries, keys and values into one request. Then come the attention output, the gate and up projections together, and the down projection. The vocabulary head adds one more. Both workers can answer in parallel, so each decode step takes

28\times4+1=113\text{ rounds}.

At a hypothetical 20 ms round trip, that is **2.26 seconds per token** before computation or bandwidth costs. Even a free GPU would struggle to deliver half a token per second. During the HTTP file request, the proxy recorded 3,842 calls per worker: one prompt pass plus 33 decode steps, each with 113 rounds.

# The short reply hides a large exchange

What if the laptop only had to send the prompt once? The second design in <a href="#fig-routes" class="quarto-xref">Figure 1</a> moves the model and its state to the workers. The client splits each token ID into a row and column of a 392\times388 table. It shares two indicator vectors instead of looking up an embedding locally. Each worker receives (392+388)\times8=6{,}240 bytes per prompt token.

That removes the model weights from the thin client. It also makes the missing 2ab term the workers’ problem. The prototype uses 64-bit arithmetic with 16 fractional bits.

A *Beaver triple* supplies shared random values u,v,uv in advance. To multiply private x and y, the workers reveal the masked differences d=x-u and e=y-v. They can then form shares of

xy=uv+dv+eu+de.

The workers add the public term de only once. Fresh triples let them trade a private multiplication for an exchange of masked values. After a fixed-point product they must also restore the scale. Shifting each share separately can lose a carry: half of 1+1 is one, but both integer halves round down to zero.

Comparisons need more coordination. The prototype uses a parallel carry network to find signs. Softmax searches for a maximum and approximates an exponential by repeated squaring. A piecewise approximation to SiLU tests seven thresholds across 3,072 coordinates. A tournament over 151,936 scores picks the next token.

<figure class="quarto-float quarto-float-fig figure">
<img src="images/traffic.svg" class="img-fluid figure-img" style="width:100.0%" alt="Simulated peer traffic: greeting 31.24 GiB, read request 178.41 GiB, final answer 308.90 GiB. Each worker returned 160, 272 and 184 bytes respectively." />
<figcaption>Figure 3: The final call returned fewer token shares than the tool request but moved more data between workers in the simulation.</figcaption>
</figure>

The final answer took 81.52 seconds in the local simulation. Its 23 token IDs cost eight bytes **per worker per ID**, or 368 bytes from both workers before framing. The two calls that made up the file task account for 487.31 GiB between peers. The greeting was a separate test.

What the counter measures

The simulator adds 16 bytes for each pair of 64-bit elements that the workers exchange to reveal a masked result. It adds the arrays locally. No datacenter link carried those bytes. The counter excludes setup, offline triple generation and network headers. It does not break down costs by operation, so the totals cannot establish what fraction came from Softmax.

# A larger model changes the question

A separate run used [MiMo-V2.6-Distill-Qwen-9B-OptiQ-4bit](https://huggingface.co/mlx-community/MiMo-V2.6-Distill-Qwen-9B-OptiQ-4bit) from a local LM Studio folder. A Metal kernel unpacked groups of 4-bit and 8-bit weights in registers. The model alternates three recurrent Gated DeltaNet blocks with one full attention block. Across 32 blocks, only eight use full attention.

Both shares ran on the same GPU. The client handled nonlinear operations and recurrent state again. A short explanation ran at 6.39 tokens per second with 8.06 GiB of active MLX memory. The final answer after reading a TypeScript file ran at 2.10 tokens per second. It correctly identified the provider, the endpoint override and the 8,192-token context window.

That result shows that packed projections can support a larger model. It does **not** show that the thin-client design scales to nine billion parameters.

## The address can be sensitive too

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) offers a useful design question, not another benchmark. Its 40 layers mix 30 Gated DeltaNet layers with ten sparse attention layers. Multi-token prediction could spread the cost of a round over several accepted tokens. The acceptance rate matters.

There is a catch. A router selects eight of 256 experts, and an embedding table uses pairs and triples of tokens as lookup keys. An operator that sees which expert ran or which address the model read has a new clue about the text. Hiding the values does not hide the access pattern. A private lookup or a shuffle among independent parties has its own cost.

# Considerations

## Who can read what?

The following guarantees apply to the **client-assisted protocol** with fresh uniform masks, protected channels and one passive observer. The demonstration on one Mac does not enforce that separation.

| Asset or event | What one worker learns |
|:---|:---|
| Prompt and chat history | Random shares of projection inputs, not token IDs. |
| Local file | Shares of new activations. The agent and proxy see the file. |
| Intermediate values | One share per projection. The client keeps the attention cache. |
| Reply and tool arguments | One contribution to the scores. The client chooses tokens. |
| Length, timing and stopping | Visible unless the protocol pads or schedules the work. |
| Both workers or a common administrator | Matching shares recover the quantized inputs. |
| A dishonest worker | It can change a result. The protocol does not verify its work. |

A compromised laptop can capture a prompt before the split or read the reply afterward. An observer who collects both unprotected streams can combine them without finding a personal key. A remote deployment still needs separate authenticated, encrypted connections and independent control of logs, backups and credentials.

## What the experiment cannot establish

The local prototypes measure computation, not deployment security. The fast benchmark uses the MLX random generator for masks. The thin-client simulation creates correlated randomness in one process and opens some values after scaling them by bounded random factors. Such a factor can still reveal a range for the original magnitude. The uniform-share proof does not cover that transcript.

A production system would need a reviewed protocol for randomness, preprocessing, nonlinear operations and integrity. A coding agent also needs a local permissions policy. A private request to open the wrong file is still a request to open the wrong file.

# Conclusions

1.  **Keep the file local when possible.** An open model on a trusted device avoids the operator problem altogether.
2.  **Check who holds both halves.** Two process IDs on one Mac are useful for timing, not for decentralizing control.
3.  **Measure a complete task.** Include the second prompt, the tool output and the peer exchanges. A greeting misses most of the cost.
4.  **Test arithmetic and model quality separately.** Fresh masks should cancel exactly. Quantization can still change an answer.

For a private repository, the cost of disclosure may exceed the cost of waiting. But if only a large organization can afford the private option, the choice of who gets to ask a question remains concentrated.

The next experiment is to train for the arithmetic. Distill a dense model with recurrent attention and quadratic gates. Compare it with private routing across three operators. Keep the file task fixed and count correct answers, seconds and bytes.

**How much extra time would you accept for a correct answer if no single provider could read the question?**

# Recommended readings

1.  Evans, Kolesnikov and Rosulek, [A Pragmatic Introduction to Secure Multi-Party Computation](https://securecomputation.org/), especially chapters 2, 3 and 6.
2.  Knott et al., [CrypTen: Secure Multi-Party Computation Meets Machine Learning](https://arxiv.org/abs/2109.00984).
3.  Apple, [MLX custom Metal kernels](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html), and the [Qwen3 implementation in MLX-LM](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/models/qwen3.py).
4.  [PyTensor Beyond PyMC: Building LLM Inference in Python](../../articles/alchemize_pytensor_mlx_gemma_3n/alchemize_pytensor_mlx_gemma_3n.html), for the ordinary local inference path.

------------------------------------------------------------------------

## Watermark

Code

``` sourceCode
%load_ext watermark
%watermark -v -p mlx,mlx_lm,numpy,watermark
```

    Python implementation: CPython
    Python version       : 3.13.18
    IPython version      : 9.19.1

    mlx      : 0.32.0
    mlx_lm   : 0.31.3
    numpy    : 2.4.6
    watermark: 2.5.0
