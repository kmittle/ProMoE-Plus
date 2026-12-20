---
name: clear-ml-writing
description: >-
  Draft, polish, and review ML/CV academic manuscripts (Abstract, Introduction,
  Methodology, Experiments, and Rebuttals) for top journals and conferences such
  as IEEE TPAMI, NeurIPS, ICML, ICLR, and CVPR. Use when writing or revising
  paper prose to achieve logical flow, fluent transitions, clear narrative arc,
  authentic researcher voice, and plain-yet-academic English that busy reviewers
  can read effortlessly.
---

# Clear ML Writing — Reviewer-Friendly Academic Prose

Write like a thoughtful researcher who built the system and understands every
detail deeply—never like someone trying to sound impressive with rare words or
convoluted syntax.

> **North Star (The Reviewer-at-Midnight Test):** Imagine a skeptical, tired
> reviewer reading your paper late at night. Every obscure word, abrupt logical
> jump, or nested clause creates friction and triggers a rejection bias. Aim for
> **five qualities simultaneously**: **Logical**, **Fluent**, **Narrative
> (story-driven)**, **Authentic (human researcher voice)**, and **Plain yet
> Academic**.

---

## 1. Narrative & Protagonist Discipline

1. **One clear protagonist.** Keep the paper's core technical contribution as the
   undisputed main character from sentence one to the conclusion.
   - Never introduce a secondary failure (e.g., "naive alignment fails") before
     introducing the main method—otherwise the main method reads like a patch for
     an auxiliary loss.
   - Never use concessive framing (`While A works...`) or defensive markers
     (`Even without X...`, `already`) that accidentally belittle the protagonist.
2. **Progressive story arc over flat lists.** Connect ideas as a natural sequence
   of researcher discoveries (e.g., *problem diagnosis -> core mechanism ->
   implicit guidance works -> explicit target brings further gains -> safe
   gradient isolation -> surprising mechanism insight*).
3. **Keep supporting ablations in their proper role.** Secondary experiments
   (e.g., biased self-estimated targets, alternative loss metrics) exist to
   validate *why* the main method works; never phrase them so strongly that they
   overshadow the primary method.
4. **Prevent easy reviewer nitpicks.**
   - Do not call a conditioning *input* an "implicit target" -> call it
     **`implicit guidance`** (contrasted with an **`explicit target`**).
   - Drop overly narrow assumptions unless formally defining a specific setup
     (e.g., say `heavy noise` instead of `heavy Gaussian noise` when speaking
     generally about diffusion models; drop redundant `Sparse` before
     `Mixture-of-Experts (MoE)` when the same sentence already states constant
     per-token compute).
   - Never claim an intermediate heuristic has "higher SNR" if it violates data
     processing intuition, and avoid framing choices that invite unanswerable
     "why not intermediate step $0.5\sigma$?" objections.

---

## 2. Sentence-Level Flow & Transitions

Apply Gopen & Swan's reader-expectation principles alongside strict micro-clarity:

1. **Motivation or risk BEFORE mechanism.** Never drop an implementation trick
   out of nowhere. State the goal or failure risk first, then the operation, then
   its direct effect.
   - ❌ `Detaching base routing scores restricts alignment updates to the corrector.`
     *(Reader thinks: "Why are we suddenly detaching scores?")*
   - ✅ `To apply this target while avoiding backbone representation distortion and preserving training stability, we detach the base routing scores so that alignment gradients update only the corrector.`
2. **Old-before-new linkage.** Begin each sentence by picking up the concept that
   closed the previous sentence (e.g., `...construct an inference-consistent clean-latent estimate.` -> `...uses this estimated clean latent as implicit guidance...`).
3. **Keep subject and verb close.** Move parenthetical qualifications out of the
   middle of a clause and into a clean trailing phrase or separate sentence.
4. **Eliminate punctuation and syntax friction:**
   - Remove em-dash interruptions (`---or when...---`) and overloaded semicolon
     chains; split into two crisp sentences.
   - Avoid repeated colons inside one paragraph (at most one high-impact colon).
   - Avoid stacked gerunds (`avoiding distorting`) and ambiguous `and` scope
     (`avoiding distorting X and causing Y`).
   - Fix Chinglish transitions: never write `meanwhile + -ing` (`meanwhile avoiding`
     ❌) -> use **`while avoiding X and preserving Y`** ✅.
5. **No bare pronouns and no synonym cycling.**
   - Replace bare `This` / `It` with `This + noun` (`This reuse`, `This conflict`,
     `This additional gain`).
   - Lock **one consistent term per concept** across the entire manuscript (e.g.,
     always `estimated clean latent`, `noisy representations`, `routing
     assignments`, `previous step`) instead of cycling synonyms.
   - Watch for accidental word/sound repetition in the same sentence (`corrector
     ... corrects`, `heavy noise at high noise levels`, `without ... without`).

---

## 3. Plain-yet-Academic Vocabulary Calibration

Strike the golden balance between pretentious GRE/AI jargon and overly casual
blog prose:

| Pretentious / Stiff (Avoid) | Too Casual / Bloggy (Avoid) | Plain & Academic Sweet Spot (Use) |
|---|---|---|
| `foster` | `help grow` | `promote`, `encourage`, `boost` |
| `rectifies erroneous routing` | `fixes routing bugs` | `reduces routing errors`, `corrects routing errors` |
| `obscures visual semantics` | `hides visual semantics` | `corrupts visual semantics` |
| `preceding step's` | `last step's` | `previous step's` |
| `confines updates to` | `keeps updates inside` | `restricts updates to`, `updates only` |
| `plunges monotonically` | `falls fast` | `drops steadily` |
| `hindered by two compounding factors` | `is harder for two reasons` | `faces two challenges` |
| `dedicates X exclusively to` | `just uses X for` | `uses X only for` |
| `heterogeneous ... workloads` | `different inputs` | `both conditional and unconditional inputs` |
| `markedly restoring` | `making much better` | `raising`, `improving` |
| `in four respects` / `establish how` | `in four things` / `tell how` | `in four ways` / `show how` |
| `such that` (in general prose) | `so` | `so that` *(natural and standard in ML papers)* |

**Ban AI clichés and throat-clearing openers:** `delve`, `leverage`, `pivotal`,
`tapestry`, `realm`, `landscape` (non-literal), `testament`, `showcase`,
`multifaceted`, `nuanced`, `cutting-edge`, `groundbreaking`, `Importantly,`,
`Notably,` (overused), `It is worth noting that`, `In order to` -> `To`.

---

## 4. Authentic Researcher Voice & Claim Calibration

1. **Use human discovery signposts sparingly and honestly.**
   - `Our previous work, X, ...` introduces prior conference foundations smoothly.
   - `We further find that ...` signals a genuine empirical progression.
   - `Interestingly, ...` works well **at most once per section** right before a
     genuinely non-obvious empirical takeaway (never for routine results).
2. **Calibrate claim strength across sections.**
   - In the **Abstract**, prefer statements that hold strictly across every tested
     scale (e.g., `preserving training stability`).
   - In the **Introduction** and **Experiments**, unpack the full empirical
     spectrum accurately (e.g., `leading to degraded generation quality or even
     training collapse` when smaller scales degrade and larger scales collapse).
3. **Never inflate or invent numbers/citations.** Use visible placeholders such as
   `\textcolor{red}{\textbf{[xxx]}}` for unfinished results, and never fabricate
   BibTeX entries.

---

## 5. Drafting & Polishing Procedure

When asked to write or polish a section, execute these steps in order:

1. **Story & Logic Pass:** Verify paragraph topic sentences, protagonist
   primacy, and motivation-before-mechanism flow across every adjacent pair of
   sentences.
2. **Clarity & Voice Pass:** Apply Sections 2–4 to replace stiff vocabulary,
   remove em-dash/semicolon clutter, enforce consistent terminology, and inject
   natural researcher pacing without losing precision.
3. **Venue & Acronym Hygiene:** Confirm every acronym is defined at first use in
   both the Abstract and main body separately; avoid symbols/equations in the
   Abstract unless venue conventions require them; check word/page budgets.
   If `check_acronyms.py` is available, run it on plain-text extracted prose.
4. **Compile Check:** Recompile the LaTeX manuscript (`pdflatex` + `bibtex`
   passes) and verify **zero errors and zero undefined reference/citation
   warnings**.
5. **Visual Layout Check:** Inspect the rendered PDF pages of modified sections
   to catch widow/orphan lines (1–2 word spillovers across columns or pages),
   awkward hyphenation, or uneven column breaks; tighten wording by 2–4 words to
   fix widows cleanly rather than hacking LaTeX spacing.
6. **Report Concisely:** Summarize the concrete edits by dimension (logic,
   clarity, voice, layout) and link the modified `.tex` and compiled `.pdf` files.
