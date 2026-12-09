# Diffusion Learnings

*A running, study-from-cold notebook. One session → one chapter. Every equation
in LaTeX, every idea built up from first principles with worked examples.*

---

## Table of contents

### Part I — Diffusion and generative modeling

**Chapter 1 — Image codecs: VAE → VQ-VAE → VQGAN → MoVQ (and where latent diffusion sits)**
- 1.1 The big picture: two separate problems
- 1.2 The evolution of the image codec
- 1.3 Architecturally, these are mostly CNN/ResNet autoencoders
- 1.4 What makes a VAE a VAE?
- 1.5 The VAE problem: KL can become too successful (posterior collapse)
- 1.6 VQ-VAE's radically different idea: make $z$ discrete
- 1.7 The VQ-VAE training problem: nearest neighbour kills the gradient
- 1.8 Straight-through estimator: lie in backward, not forward
- 1.9 VQ-VAE has three learning jobs
- 1.10 Why codebook + commitment separately?
- 1.11 EMA gives an even cleaner interpretation of codebook learning
- 1.12 Why pixel MSE alone can produce blurry reconstruction
- 1.13 Three complementary reconstruction pressures
- 1.14 LPIPS from beginning to end
- 1.15 PatchGAN is a CNN critic of local realism
- 1.16 VQGAN = VQ representation + perceptual realism
- 1.17 MoVQ: what was left to improve?
- 1.18 MoVQ also injects the codes repeatedly into the decoder
- 1.19 The important latent distinction (three different "latents")
- 1.20 This explains the evolution of the actual generation systems
- 1.21 Why the DALL·E 2 prior can help diversity
- 1.22 The final mental map

**Chapter 2 — Training mechanics: normalization, CNNs, and the Adam/AdamW family**
- 2.1 CNN translation behavior: equivariance vs invariance
- 2.2 Normalization: BatchNorm / GroupNorm / LayerNorm / RMSNorm
- 2.3 Adam: an adaptive per-coordinate learning rate
- 2.4 Why large normalized weights can still be undesirable
- 2.5 L2 regularization
- 2.6 Why AdamW exists
- 2.7 Weight decay does not normally flip signs

**Chapter 3 — Diffusion sampling: DDPM, Spaced DDPM, DDIM**
- 3.1 Forward vs generation, and the DDPM chain
- 3.2 Collapsing Gaussian steps → Spaced DDPM
- 3.3 DDIM: a deterministic trajectory between arbitrary noise levels
- 3.4 Spaced DDPM vs DDIM, and the modern picture

**Chapter 4 — The Diffusion Handbook (Parts I–X)** *(pending source recovery — see note)*

**Chapter 5 — Image conditioning: vision encoder + image projector**
- 5.1 Two kinds of conditioning: semantic vs pixel-aligned
- 5.2 Image conditioning as tokens: $I = P_{\rm img}(E_{\rm vision}(x_0))$
- 5.3 Why encode the *clean* image, and why a projector at all
- 5.4 Where $I$ actually enters: decoupled cross-attention
- 5.5 Tokens vs channel-concat: choosing by whether the pixels line up

**Chapter 6 — Flow matching and few-step generators: FM → Consistency → FMM → AYF → MeanFlow → iMF**
- 6.0 One notation for the whole family
- 6.1 Flow matching: a probability path from data to noise
- 6.2 Conditional velocity vs marginal velocity
- 6.3 Why conditional flow matching works (the MSE argument)
- 6.4 The continuity equation: why the ODE transports $p_t$
- 6.5 Straight interpolant trajectory vs probability-flow trajectory
- 6.6 Sampling, and the motivation for few-step methods
- 6.7 Consistency models: predict the endpoint directly
- 6.8 Consistency distillation and consistency training
- 6.9 Flow map matching: the two-time solution operator
- 6.10 The Lagrangian identity and FMM-LMD
- 6.11 The Eulerian identity and FMM-EMD
- 6.12 The JVP tangent $(v_s,1,0)$, and why it is expensive
- 6.13 Direct FMM from scratch: cycle + dynamics
- 6.14 AYF: stop-gradient the residual, use it as a direction
- 6.15 MeanFlow: learn the average velocity
- 6.16 The MeanFlow identity and its JVP target
- 6.17 iMF: a network-independent, guidance-flexible target
- 6.18 The unifying view: what object does the network learn?

**Chapter 7 — Guidance: tilting a generative prior toward a reward**
- 7.1 The distribution-level goal: reward minus KL
- 7.2 The optimal tilted distribution $q^\ast\propto p_{\rm gen}e^{R/\beta}$
- 7.3 Classifier guidance and CFG
- 7.4 Universal guidance: reward on the predicted clean image
- 7.5 Manifold-preserving guidance (MPGD)
- 7.6 Optimizing the starting noise
- 7.7 Fine-tuning the generator (AlignProp)
- 7.8 Flow-map terminal guidance: a short backprop graph

**Chapter 8 — Application: maximizing fMRI ROI activation with generative priors**
- 8.1 The ROI reward from a differentiable brain encoder
- 8.2 Method A — BrainDiVE-style step-by-step diffusion guidance
- 8.3 Method B — specificity: "X but not Y"
- 8.4 Normalizing voxel responses
- 8.5 Methods C–F — manifold guidance, noise optimization, flow-map, LoRA
- 8.6 Method G — optimize a distribution, not a single image
- 8.7 The real adversary: encoder reward hacking
- 8.8 A three-level plan, and the master gradient

**Chapter 9 — MeanFlow and iMF in depth: moving targets, JVP noise, and guidance intervals**
- 9.1 The moving-target problem: stop-gradient ≠ fixed target
- 9.2 Conditional and unconditional FM share the label $\epsilon-x$
- 9.3 Second derivatives are not inherently noisy
- 9.4 Noisy $v_c$ *inside* the JVP: $J\eta$ and its covariance
- 9.5 The Jacobian SVD: which directions amplify noise
- 9.6 SVD vs PCA
- 9.7 Label noise vs tangent noise: why iMF's reversal helps
- 9.8 CFG inside original MeanFlow
- 9.9 Two independent axes: conditional/unconditional vs $r=t$ / $r<t$
- 9.10 Why original MF bakes in the CFG scale
- 9.11 iMF makes $\omega$ an input: embedding and in-context conditioning
- 9.12 The guidance interval $[t_{\min},t_{\max}]$ and 1-NFE
- 9.13 Guidance interval vs number of inference steps
- 9.14 The full FM → MF → modified MF → iMF ladder

**Chapter 10 — Conditioning plumbing: LayerNorm affine, adaLN(-Zero), Fourier features, and how iMF tokenizes every condition**
- 10.1 Plain LayerNorm, and what "no-affine" actually means
- 10.2 adaLN: the condition supplies the affine
- 10.3 adaLN-Zero: a condition-gated residual, initialized to zero
- 10.4 Two different "zeros": adaLN-Zero conditioning vs zero-initialized residual branches
- 10.5 What an MLP is, and why two linear layers and not one
- 10.6 Fourier features: why sin/cos of a scalar lets an MLP learn complicated functions
- 10.7 Fourier-time frequency vs RoPE positional frequency — same tool, different variable
- 10.8 What original MeanFlow actually did: adaLN-Zero on a summed condition vector
- 10.9 What iMF does instead: tokenize every condition (8 class tokens, 4 per scalar)
- 10.10 How each iMF scalar becomes tokens: sin/cos → 2-layer MLP → replicate → type embedding
- 10.11 iMF removes adaLN-Zero conditioning but keeps zero-initialized residuals
- 10.12 The iMF auxiliary velocity head: shared trunk, last 8 layers unshared, JVP-only

### Part II — World Models

#### Section II.A — Video world models & consistency evaluation

**Chapter 11 — Evaluating world-model consistency: semantic similarity, revisits, and MEt3R**
- 11.1 Global semantic similarity: exactly what is compared
- 11.2 Two different tests: revisit fidelity vs multiview consistency
- 11.3 MEt3R step by step
- 11.4 Why DUSt3R and not VGGT? (and how to test a swap)
- 11.5 Evidence, blind spots, and the four-measurement protocol

**Chapter 12 — Memory in streaming video world models: WorldPlay, WorldCrafter, World-T³**
- 12.1 Units and the core problem
- 12.2 Positional encoding refresher: 3-D RoPE
- 12.3 WorldPlay: retrieve raw frames and renumber them
- 12.4 WorldCrafter: re-render memory from the upcoming camera
- 12.5 World-T³: memory in the weights
- 12.6 How long, how many GB, how long kept
- 12.7 ORBIA: an independent benchmark, step by step
- 12.8 Are the three papers comparable?
- 12.9 Flow matching, samplers, and what "no CFG" means
- 12.10 Several models on one GPU
- 12.11 Camera geometry with explicit coordinate frames
- 12.12 Four ways to hand the camera to a network
- 12.13 Which coordinate frame each step runs in, per model
- 12.14 Discrete keys and Dual Action (WorldPlay only)
- 12.15 Inside one DiT block, per model
- 12.16 Training recipes, stage by stage
- 12.17 DMD: student, teacher, critic
- 12.18 Self-Forcing, Context Forcing, and what each paper actually does
- 12.19 Pros, cons, and paper ideas
- 12.20 The metrics each paper reports, step by step
- 12.21 Each paper's limitations, in full
- 12.22 Which limitations are still open? (literature scan, December 2026)
- 12.23 Paper ideas: incremental and ambitious

#### Section II.B — JEPA & latent world models

**Chapter 13 — The JEPA family: from masked feature prediction to latent world models for planning**
- 13.1 Representation learning vs action prediction
- 13.2 The shared problem: collapse, and three defences
- 13.3 I-JEPA: predicting hidden image regions in feature space
- 13.4 V-JEPA: the same idea on video
- 13.5 V-JEPA 2 and V-JEPA 2-AC: observation first, interaction second
- 13.6 V-JEPA 2.1: making local features useful too
- 13.7 DINO-WM: dynamics on top of a frozen encoder
- 13.8 JEPA-WMs: what actually makes latent planning work
- 13.9 LeJEPA: anti-collapse by explicit distribution regularization
- 13.10 LeWorldModel (LeWM): perception and dynamics learned together
- 13.11 Connecting JEPA back to consistency evaluation

#### Section II.C — Geometry for world models

**Chapter 14 — 3D reconstruction, camera geometry and camera-conditioned video world models**
- 14.1 Intrinsics, extrinsics, projection and unprojection
- 14.2 Focal length, object size, depth ambiguity and field of view
- 14.3 Epipolar geometry: why one pixel becomes a line
- 14.4 When a homography works
- 14.5 Metric scale is fundamentally ambiguous
- 14.6 From SfM to DUSt3R
- 14.7 VGGT: joint multiview reconstruction in one forward pass
- 14.8 VGGT-Ω: what changed
- 14.9 Rendering reconstructed geometry
- 14.10 The normalization and modulation family
- 14.11 Camera conditioning: reconstruction vs generation
- 14.12 Plücker, PRoPE and UCPE: properties compared
- 14.13 WorldPlay, WorldCrafter and World-T³ through the geometry lens
- 14.14 Where reconstruction models already plug into world models

---
---

# Part I — Diffusion and generative modeling

*Chapters 1–10: image codecs, training mechanics, diffusion sampling, conditioning, flow matching and few-step generators, guidance, and an fMRI application.*

---
---

# Chapter 1: Image codecs — VAE → VQ-VAE → VQGAN → MoVQ (and where latent diffusion sits)

This chapter builds the clean mental model tying together the whole image-codec
story — from VAE to VQ-VAE to VQGAN to MoVQ — plus the losses, straight-through
gradients, LPIPS/GAN, and *why* these systems evolved the way they did. The
recurring theme: modern image generators separate **compressing images** from
**generating good compressed representations**, and almost every design choice
below is an answer to "how should we compress an image so reconstruction is
excellent, the latent is easy to model, and generation is cheap?"

## 1.1 The big picture: two separate problems

Modern image generation often separates:

$$ \boxed{\text{compress/decompress images}} $$

from:

$$ \boxed{\text{generate good compressed representations}}. $$

The first is the image codec:

$$ x \xrightarrow{E} z \xrightarrow{D} \hat x. $$

The second can be diffusion, flow matching, autoregression, etc.:

$$ \epsilon \xrightarrow[\text{text}]{\text{generative model}} z \xrightarrow{D} x. $$

This distinction explains Stable Diffusion:

$$ \text{text}+\text{noise} \xrightarrow{\text{latent diffusion}} z \xrightarrow{\text{VAE decoder}} x. $$

And Kandinsky 2.1:

$$ \text{text} \rightarrow z_I^{CLIP} \rightarrow \text{diffusion in MoVQ latent space} \rightarrow z^{MoVQ} \rightarrow \text{MoVQ decoder} \rightarrow x. $$

MoVQ isn't doing the text-to-image reasoning. It's primarily an image
compressor/decompressor.

## 1.2 The evolution of the image codec

The easiest history to remember is:

$$ \boxed{ \text{VAE} \rightarrow \text{VQ-VAE} \rightarrow \text{VQGAN} \rightarrow \text{MoVQ} } $$

but these aren't simply newer versions replacing one another. They make different
bottleneck choices.

**VAE**

$$ x \xrightarrow{\text{CNN encoder}} (\mu,\sigma) $$

sample:

$$ z=\mu+\sigma\epsilon,\qquad \epsilon\sim N(0,I) $$

then:

$$ z\xrightarrow{\text{CNN decoder}}\hat x. $$

Continuous stochastic latent.

**VQ-VAE**

$$ x \xrightarrow{\text{CNN encoder}} z_e \xrightarrow{\text{nearest codebook vector}} z_q \xrightarrow{\text{CNN decoder}} \hat x. $$

Discrete latent.

**VQGAN**

Basically:

$$ \boxed{\text{stronger VQ-VAE + perceptual reconstruction + adversarial training}} $$

to get much better perceptual image quality.

**MoVQ**

Builds on the VQGAN family but improves how much information discrete codes can
represent and how the decoder uses them.

## 1.3 Architecturally, these are mostly CNN/ResNet autoencoders

For images, the classic structure is approximately:

$$ 256\times256\times3 $$ $$ \downarrow\quad \text{Conv + ResBlocks} $$ $$ 128\times128\times C $$ $$ \downarrow $$ $$ 64\times64\times2C $$ $$ \downarrow $$ $$ 32\times32\times4C $$ $$ \downarrow $$ $$ \boxed{z}. $$

Then the decoder mirrors this:

$$ z \rightarrow 32^2 \rightarrow64^2 \rightarrow128^2 \rightarrow256^2\times3. $$

A typical residual block looks approximately like:

$$ F \rightarrow GN \rightarrow SiLU/ReLU \rightarrow Conv_{3\times3} \rightarrow GN \rightarrow activation \rightarrow Conv_{3\times3} $$

plus:

$$ +\;F $$

for the residual connection.

Different models use somewhat different exact blocks, but that's the overall
architecture. Transformers can and increasingly do appear in image
tokenizers/codecs, but CNNs remain attractive because the codec mostly needs
efficient local processing. Global self-attention over every high-resolution
spatial position is expensive.

Hence the very natural division:

$$ \boxed{ \text{efficient CNN/hybrid codec} + \text{powerful Transformer/DiT in compressed space}. } $$

## 1.4 What makes a VAE a VAE?

The encoder doesn't produce one deterministic $z$. It produces a distribution:

$$ q_\phi(z|x) = N(\mu(x),\operatorname{diag}(\sigma^2(x))). $$

Then:

$$ z=\mu+\sigma\epsilon. $$

There are two competing objectives. Reconstruct:

$$ L_{\rm rec}(x,\hat x) $$

while making latent distributions resemble:

$$ p(z)=N(0,I). $$

So:

$$ \boxed{ L_{\rm VAE} = L_{\rm rec} + \beta\, D_{KL}(q_\phi(z|x)\|N(0,I)). } $$

The KL term makes latent space organized and sampleable. Instead of every image
being mapped somewhere arbitrary:

```
cat      -> [500, -82, 1300, ...]
dog      -> [-9000, 72, 4, ...]
chair    -> [18273, -3, ...]
```

we encourage the aggregate representation toward a known, manageable region. This
is particularly useful when another generative model must operate in that latent
space.

## 1.5 The VAE problem: KL can become too successful (posterior collapse)

Suppose the decoder is powerful enough to model $x$ without using $z$. Then
compare:

$$ \text{use }z: \quad L_{\rm rec}=1.0,\ KL=4 $$

versus:

$$ \text{ignore }z: \quad L_{\rm rec}=1.2,\ KL=0. $$

The second has lower total loss. Therefore:

$$ q(z|x)\rightarrow p(z). $$

But then $q(z|x)$ barely depends on $x$, so $z$ contains little information. That's:

$$ \boxed{\text{posterior collapse}}. $$

This is especially problematic with very powerful autoregressive decoders.

**Compact recap (the tug-of-war).** Posterior collapse in VAEs: KL pushes
$q(z|x)$ toward the prior, which can erase information about $x$. Reconstruction
losses push the opposite way by requiring $z$ to preserve enough information to
rebuild the input. LPIPS helps preserve perceptually meaningful structure; GAN
loss pushes reconstructions toward looking like real images.

## 1.6 VQ-VAE's radically different idea: make $z$ discrete

Create a dictionary:

$$ \boxed{ \mathcal E= \{e_1,e_2,\ldots,e_K\} } $$

where $e_k\in\mathbb R^D$. The encoder outputs:

$$ z_e \in \mathbb R^{h\times w\times D}. $$

At every spatial position $z_e[i,j]\in\mathbb R^D$, find:

$$ \boxed{ k^* = \arg\min_k \|z_e[i,j]-e_k\|^2. } $$

Then replace $z_e[i,j]$ with:

$$ \boxed{ z_q[i,j]=e_{k^*}. } $$

So the decoder never sees the arbitrary continuous encoder vector. It sees a
member of a finite learned vocabulary. You can think of the codes as learned
visual words, although they need not correspond cleanly to human concepts.

## 1.7 The VQ-VAE training problem: nearest neighbour kills the gradient

The quantizer is:

$$ Q(z_e)=e_{\arg\min_k\|z_e-e_k\|}. $$

It's piecewise constant. If $e_1=0,\ e_2=10$, then approximately:

$$ Q(z)= \begin{cases} 0&z<5\\ 10&z>5. \end{cases} $$

Almost everywhere:

$$ \boxed{ \frac{\partial Q}{\partial z}=0. } $$

Therefore the true reconstruction gradient would give:

$$ \frac{\partial L}{\partial z_e} = \frac{\partial L}{\partial z_q} \underbrace{ \frac{\partial z_q}{\partial z_e} }_{0} =0. $$

The encoder couldn't learn from reconstruction.

## 1.8 Straight-through estimator: lie in backward, not forward

Forward remains genuinely discrete:

$$ \boxed{z_q=Q(z_e)}. $$

But backward pretends:

$$ \boxed{ \frac{\partial z_q}{\partial z_e} \approx I. } $$

Therefore:

$$ \boxed{ \frac{\partial L}{\partial z_e} \approx \frac{\partial L}{\partial z_q}. } $$

This is not the mathematically correct local derivative — it's a useful
surrogate. The decoder effectively says: *if my latent input moved this
direction, reconstruction would improve.* STE copies that signal to the encoder.
Then $z_e$ moves continuously until potentially crossing a nearest-neighbour
boundary:

$$ e_{17}\rightarrow e_{42}. $$

So the surrogate gradient eventually changes the actual discrete decision. That's
why it works despite being biased.

## 1.9 VQ-VAE has three learning jobs

This is the cleanest way to remember its losses. We have three components:

$$ \boxed{\text{encoder}} \qquad \boxed{\text{codebook}} \qquad \boxed{\text{decoder}}. $$

**Job 1: reconstruct the image**

$$ L_{\rm rec} = \|x-D(z_q)\|^2. $$

This trains the decoder directly and the encoder through STE.

**Job 2: make dictionary vectors follow encoder clusters**

$$ \boxed{ L_{\rm code} = \|\operatorname{sg}[z_e]-e_k\|^2. } $$

Only $e_k$ gets this gradient.

**Job 3: make encoder commit to the dictionary**

$$ \boxed{ L_{\rm commit} = \beta \|z_e-\operatorname{sg}[e_k]\|^2. } $$

Only the encoder gets this gradient. Together:

$$ \boxed{ L_{\rm VQ} = L_{\rm rec} + L_{\rm code} + \beta L_{\rm commit}. } $$

## 1.10 Why codebook + commitment separately?

Because they represent opposite responsibilities:

$$ \boxed{ e_k\rightarrow z_e } $$

means *dictionary: move toward the encoder representations assigned to you.* While:

$$ \boxed{ z_e\rightarrow e_k } $$

means *encoder: don't move arbitrarily far from the discrete representation your
decoder actually receives.* The second can be weaker ($\beta<1$). This means:
give the encoder freedom to discover useful representations, let the dictionary
chase those representations strongly, but keep enough commitment that encoder
outputs and actual quantized inputs don't diverge.

If $\beta$ is huge: the encoder gets trapped around existing codes. If $\beta$ is
too small: the encoder can outrun/drift away from its codebook. That's why
separating the two is useful.

## 1.11 EMA gives an even cleaner interpretation of codebook learning

Instead of gradient-descent updating code $e_k$, collect encoder outputs assigned
to it:

$$ z_e^{(1)},z_e^{(2)},\ldots $$

Calculate their mean $\bar z_k$. Then approximately:

$$ \boxed{ e_k \leftarrow \gamma e_k + (1-\gamma)\bar z_k. } $$

So the codebook behaves like online $k$-means. Then responsibilities become very
clean:

$$ \boxed{ \text{encoder} \xleftarrow{\text{gradient}} L_{\rm rec}+L_{\rm commit} } $$ $$ \boxed{ \text{decoder} \xleftarrow{\text{gradient}} L_{\rm rec} } $$ $$ \boxed{ \text{codebook} \xleftarrow{\text{EMA}} \text{encoder cluster centers}. } $$

## 1.12 Why pixel MSE alone can produce blurry reconstruction

Compression means $x\rightarrow z$ throws away information. Suppose after
compression the decoder can't know whether the original contained texture $A$,
$B$, or $C$. For MSE:

$$ \hat x = \arg\min_y E[\|X-y\|^2\,|\,z]. $$

The optimum is:

$$ \boxed{ \hat x=E[X\,|\,z]. } $$

That's the conditional mean. If hair could occur at several slightly different
locations, averaging them can produce:

$$ \boxed{\text{smooth/blurry hair}}. $$

This isn't because MSE is a bad metric mathematically. It's because under
uncertainty, squared error rewards averaging. With unlimited information capacity
and perfect reconstruction, this issue could largely disappear. Compression makes
it important.

**Compact recap.** Why MSE blurs: if the latent loses information and one $z$ is
compatible with multiple possible images, minimizing squared error gives the
conditional mean $E[x|z]$. Averaging multiple plausible sharp images can look
blurry. LPIPS changes the geometry by comparing deep visual features rather than
exact pixels, so a coherent sharp structure can sometimes be preferable to a
pixelwise average. GAN strengthens the pressure toward realistic-looking outputs.

## 1.13 Three complementary reconstruction pressures

This became a major idea in VQGAN/perceptual autoencoders.

**Pixel loss**

$$ L_{\rm pixel} = \|x-\hat x\|_1 \quad\text{or}\quad \|x-\hat x\|_2^2. $$

Asks: *"Are these exact pixel values close?"* — an excellent anchor to the
particular target.

**LPIPS**

$$ L_{\rm LPIPS} = d_{\rm perceptual}(x,\hat x). $$

Asks: *"Does this perceptually resemble this target?"* — allows some pixel
disagreement while preserving perceptually important structure.

**GAN**

$$ L_{\rm GAN} $$

asks: *"Does this look like it came from the real-image distribution?"* — it does
not ask directly whether every hair matches the original hair. So:

$$ \boxed{ \text{pixel} = \text{exact target anchor} } $$ $$ \boxed{ \text{LPIPS} = \text{perceptual target similarity} } $$ $$ \boxed{ \text{GAN} = \text{realism/manifold pressure}. } $$

This is why LPIPS and GAN are not redundant.

## 1.14 LPIPS from beginning to end

Take $x,\hat x$. Run both through the same frozen pretrained visual network:

$$ x\rightarrow\phi_1(x),\ldots,\phi_L(x) $$ $$ \hat x\rightarrow \phi_1(\hat x),\ldots,\phi_L(\hat x). $$

At layer $l$: $\phi_l(x) \in \mathbb R^{H_l\times W_l\times C_l}$. Normalize
feature vectors along channels:

$$ \tilde\phi_l(x)_{hw} = \frac{\phi_l(x)_{hw}} {\|\phi_l(x)_{hw}\|}. $$

Calculate:

$$ \Delta_{lhwc} = \tilde\phi_l(x)_{hwc} - \tilde\phi_l(\hat x)_{hwc}. $$

Square and weight channels:

$$ d_{lhw} = \sum_c w_{lc}^2\Delta_{lhwc}^2. $$

Average spatially:

$$ D_l = \frac1{H_lW_l} \sum_{h,w}d_{lhw}. $$

Sum layers:

$$ \boxed{ LPIPS(x,\hat x)=\sum_l D_l. } $$

The $w_l$'s were calibrated using human perceptual judgments so that the
resulting distance better predicts which image humans perceive as closer to a
reference. During VQGAN/VAE training, LPIPS is frozen. But:

$$ \boxed{ \text{frozen}\neq\text{no gradient}. } $$

Gradient flows:

$$ L_{\rm LPIPS} \rightarrow \hat x \rightarrow \text{decoder} \rightarrow\cdots $$

without updating LPIPS's own weights.

**Compact recap.** LPIPS: pass both images through a frozen CNN, take feature
vectors at several layers and spatial locations, normalize those vectors, compare
their differences, apply learned per-channel perceptual weights, average over
space, and sum across layers. Because normalized squared Euclidean distance is
closely related to cosine distance, LPIPS is effectively comparing feature
direction with learned importance across channels.

**CNN translation behavior.** Convolutional feature maps are mainly
translation-equivariant: shift the image, and the feature map shifts. Invariance
appears when location is deliberately discarded, such as through global pooling.
LPIPS keeps spatial feature maps, so it is not fully translation invariant.

## 1.15 PatchGAN is a CNN critic of local realism

Input: $256\times256\times3$. The CNN discriminator produces progressively richer
features:

$$ 256^2\times3 \rightarrow128^2\times64 \rightarrow64^2\times128 \rightarrow32^2\times256 \rightarrow\cdots $$

At one spatial location there may be $F[i,j]\in\mathbb R^{512}$. That's not just
one number — it is a rich description of a large receptive field in the original
image. A final convolution turns $\mathbb R^{512}\rightarrow\mathbb R$ at every
location. So the final discriminator output is something like:

$$ D(x)\in\mathbb R^{30\times30}. $$

Every element asks approximately:

$$ \boxed{ \text{"Does the corresponding receptive field look locally real?"} } $$

The patches overlap — you don't manually cut the image — and convolutional weight
sharing means the same learned realism detectors operate across the image.

## 1.16 VQGAN = VQ representation + perceptual realism

This is the conceptual jump.

**VQ-VAE**

$$ x \rightarrow E \rightarrow z_e \rightarrow VQ \rightarrow z_q \rightarrow D \rightarrow\hat x $$

primarily reconstruction + VQ losses.

**VQGAN** — same broad architecture:

$$ x \rightarrow E \rightarrow z_e \rightarrow VQ \rightarrow z_q \rightarrow D \rightarrow\hat x $$

but train reconstruction using something closer to:

$$ \boxed{ L = L_{\rm pixel/perceptual} + L_{\rm codebook} + L_{\rm commitment} + \lambda L_{\rm GAN}. } $$

Now the codec is allowed to use its limited bits for perceptually important
information rather than obsessing entirely over exact pixel errors.

## 1.17 MoVQ: what was left to improve?

A VQGAN might map nearby/similar encoder vectors to the same code:

$$ z_e^A\rightarrow e_{17} \qquad z_e^B\rightarrow e_{17}. $$

Then the decoder sees exactly $e_{17}$ in both places. This can limit local
representational richness and contribute to repeated patterns/artifacts. MoVQ
addresses this in two notable ways.

**More combinations per spatial position.** Instead of one 256-D vector selecting
one code, split:

$$ 256=64+64+64+64. $$

Then:

$$ z_e[i,j] = [z^1,z^2,z^3,z^4]. $$

Each selects independently $(k_1,k_2,k_3,k_4)$. If $K=1024$, you have:

$$ \boxed{K^4} $$

possible combinations at each spatial location without storing a literal
$K^4$-entry codebook.

## 1.18 MoVQ also injects the codes repeatedly into the decoder

Instead of only $z_q\rightarrow D$, it uses:

$$ \boxed{ F_l = \gamma_l(z_q)\odot GN(F_{l-1}) + \beta_l(z_q). } $$

Here $F_{l-1}$ is the decoder's current feature tensor. GroupNorm normalizes it.
Then learned $1\times1$ convolutions produce spatially varying $\gamma_l(z_q)$ and
$\beta_l(z_q)$: $\gamma$ scales features, $\beta$ shifts features. Therefore the
discrete representation repeatedly tells the decoder: *"at this spatial region,
amplify/suppress/shift these channels this way."* It's much stronger conditioning
than simply giving $z_q$ once at the bottom.

## 1.19 The important latent distinction (three different "latents")

This was one of the biggest conceptual points from the entire discussion. There
are at least three completely different things people casually call "latent."

**CLIP image latent** $z_I^{CLIP}$ — global semantic representation:

$$ \boxed{\text{"What kind of image/content is this?"}} $$

Not designed to reconstruct every pixel.

**VAE / VQ / MoVQ latent** $z^{VAE},\ z^{VQ},\ z^{MoVQ}$ — spatial compressed
image representation:

$$ \boxed{\text{"Compressed information from which I can reconstruct the image."}} $$

**Diffusion latent state** $z_t$ — a noisy intermediate state:

$$ z_t = \sqrt{\bar\alpha_t}\,z_0 + \sqrt{1-\bar\alpha_t}\,\epsilon. $$

Totally different from the other two.

## 1.20 This explains the evolution of the actual generation systems

**DALL·E 1** — no diffusion:

$$ \text{text} \rightarrow \text{autoregressive Transformer} \rightarrow \text{discrete dVAE image tokens} \rightarrow \text{dVAE decoder} \rightarrow x. $$

**GLIDE** — no image autoencoder bottleneck for the main generation:

$$ \text{text} \rightarrow \text{pixel diffusion} \rightarrow 64^2 \rightarrow \text{diffusion SR}. $$

**DALL·E 2 / unCLIP**:

$$ \text{text} \xrightarrow{CLIP} z_T \xrightarrow{\text{diffusion prior}} z_I^{CLIP} $$

then:

$$ z_I^{CLIP} \rightarrow \text{pixel diffusion at }64^2 \rightarrow \text{diffusion SR} \rightarrow1024^2. $$

So DALL·E 2's main image diffusion happens in pixels, not a VAE spatial latent
like Stable Diffusion.

**Karlo** — similar unCLIP concept:

$$ \text{text} \rightarrow CLIP\ image\ prior \rightarrow 64^2\ pixel\ diffusion \rightarrow fast\ SR. $$

**Stable Diffusion** — different:

$$ x \rightarrow \boxed{\text{VAE latent}} $$

and diffusion learns $\text{t}+\text{noise} \rightarrow z^{VAE}$, then:

$$ z^{VAE} \xrightarrow{\text{VAE decoder}} x. $$

The expensive iterative process happens in compressed space.

**Kandinsky 2.1** — combines ideas:

$$ \text{text} \rightarrow z_I^{CLIP} $$

then:

$$ z_I^{CLIP}+\text{text} \rightarrow \text{diffusion in MoVQ spatial latent} $$

then:

$$ z^{MoVQ} \xrightarrow{\text{MoVQ decoder}} x. $$

So conceptually:

$$ \boxed{ \text{unCLIP semantic prior} + \text{Stable-Diffusion-style latent generation} + \text{MoVQ codec}. } $$

## 1.21 Why the DALL·E 2 prior can help diversity

A direct model learns $p(x|c)$. DALL·E 2 explicitly factorizes:

$$ \boxed{ p(x|c) = \int p(x|z_I,c)\, p(z_I|c)\,dz_I. } $$

So for "a corgi on a beach" the prior can first sample:

$$ z_I^1=\text{close-up} \qquad z_I^2=\text{running through water} \qquad z_I^3=\text{beside a surfboard}. $$

Then the decoder renders the selected interpretation. Conceptually:

$$ \boxed{ \text{prior chooses visual interpretation} } $$

then the decoder realizes it. A sufficiently powerful direct model can learn this
implicitly, so the prior is not mathematically necessary. It is an architectural
factorization / inductive bias.

## 1.22 The final mental map

If you remember only this, remember:

$$ \boxed{ \begin{array}{c} \textbf{VAE}\\ \text{continuous Gaussian latent}\\ L_{\rm rec}+KL \end{array} } $$ $$ \downarrow $$ $$ \boxed{ \begin{array}{c} \textbf{VQ-VAE}\\ \text{discrete learned dictionary}\\ L_{\rm rec}+L_{\rm code}+L_{\rm commit}\\ \text{STE handles quantization} \end{array} } $$ $$ \downarrow $$ $$ \boxed{ \begin{array}{c} \textbf{VQGAN}\\ \text{better perceptual VQ codec}\\ +\ LPIPS/perceptual\\ +\ GAN \end{array} } $$ $$ \downarrow $$ $$ \boxed{ \begin{array}{c} \textbf{MoVQ}\\ \text{VQGAN-family codec}\\ +\text{multichannel quantization}\\ +\text{spatial decoder modulation} \end{array} } $$

while the alternative branch is:

$$ \boxed{ \begin{array}{c} \textbf{KL-VAE / perceptual VAE}\\ \text{continuous spatial latent}\\ +\text{perceptual/adversarial reconstruction}\\ \text{used by latent-diffusion family} \end{array} } $$

And on top of whichever codec you choose, you can train a powerful generative
model:

$$ \boxed{ \text{AR Transformer / diffusion / flow / DiT} } $$

to learn the distribution of those latents.

The conceptual evolution is therefore not simply "VAE got replaced by VQ-VAE got
replaced by VQGAN got replaced by MoVQ." It is:

$$ \boxed{ \text{How should we compress an image so that} \atop \text{(1) reconstruction is excellent,} \quad \text{(2) the latent is easy to model,} \quad \text{(3) generation is computationally cheap?} } $$

VAE and VQ-style codecs give different answers to that tradeoff, and modern image
generators build the expensive semantic/generative model on top of that
compressed representation rather than repeatedly reasoning over full-resolution
RGB pixels.

> **Key takeaway.** Separate the two problems: a codec ($x\to z\to\hat x$) and a
> generator over $z$. VAE regularizes a continuous latent with KL (risking
> posterior collapse); VQ-VAE swaps to a discrete codebook, needing the
> straight-through estimator plus codebook + commitment losses; VQGAN adds
> LPIPS + PatchGAN so limited bits buy *perceptual* quality; MoVQ enriches codes
> (multi-channel quantization → $K^4$ combinations) and modulates the decoder
> with them ($F_l=\gamma_l(z_q)\odot GN(F_{l-1})+\beta_l(z_q)$). Never conflate
> the three "latents" — CLIP semantic $z_I^{CLIP}$, spatial codec $z^{VAE/VQ}$,
> and noisy diffusion state $z_t$.

---
---

# Chapter 2: Training mechanics — normalization, CNNs, and the Adam/AdamW family

This chapter collects the optimizer and normalization machinery that sits under
almost every model in this notebook. The through-line: normalization decides
*what statistic* a layer is invariant to, and the optimizer decides *how* a
parameter moves — and the two interact (normalized nets care about weight
*direction*, which is why weight decay is handled the way it is).

## 2.1 CNN translation behavior: equivariance vs invariance

Convolutional feature maps are mainly translation-equivariant: shift the image,
and the feature map shifts. Invariance appears when location is deliberately
discarded, such as through global pooling. LPIPS keeps spatial feature maps, so
it is not fully translation invariant.

## 2.2 Normalization: BatchNorm / GroupNorm / LayerNorm / RMSNorm

BatchNorm normalizes each channel using statistics across batch and spatial
positions. GroupNorm avoids dependence on the batch by normalizing groups of
channels within each image across channel-group, height, and width. LayerNorm
normalizes each token across its hidden dimensions. RMSNorm mainly normalizes
vector magnitude and skips explicit mean subtraction.

## 2.3 Adam: an adaptive per-coordinate learning rate

For each parameter, Adam tracks

$$ m_t\approx\text{smoothed gradient} $$

and

$$ v_t\approx\text{smoothed squared gradient}. $$

The update is roughly

$$ -\eta\frac{m_t}{\sqrt{v_t}}. $$

So Adam behaves like an adaptive learning rate per parameter coordinate. It
normalizes gradient scale; it does not directly control the size of the parameter
itself.

## 2.4 Why large normalized weights can still be undesirable

If normalization makes $w$ and $100w$ behave almost identically in the forward
pass, the norm of $w$ can drift. But for a fixed-size update $\Delta w$, a larger
$\|w\|$ means a smaller change in its direction:

$$ \frac{\|\Delta w\|}{\|w\|}\downarrow. $$

In normalized networks, direction can matter more than magnitude, so this can
effectively slow learning.

## 2.5 L2 regularization

Adding

$$ \frac{\lambda}{2}\|w\|^2 $$

to the loss gives gradient

$$ \lambda w, $$

because

$$ \nabla_w \frac{\lambda}{2}\|w\|^2=\lambda w. $$

With plain SGD this creates

$$ w_{t+1}=w_t-\eta g-\eta\lambda w_t. $$

## 2.6 Why AdamW exists

If you put $\lambda w$ inside Adam's gradient, Adam also rescales the
regularization according to past gradient statistics $m,v$. Then equal-sized
weights can shrink by different amounts. AdamW separates them:

$$ w_{t+1} = w_t - \eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} - \eta\lambda w_t. $$

So gradient adaptation depends on gradient history, while weight shrinkage depends
directly on $w$.

## 2.7 Weight decay does not normally flip signs

Ignoring the task gradient,

$$ w_{t+1}=(1-\eta\lambda)w_t. $$

For the usual case $0<\eta\lambda\ll1$, this gently shrinks $w$ toward zero
without crossing it.

> **Key takeaway.** Adam adapts the *step per coordinate* from gradient history
> ($m_t/\sqrt{v_t}$); weight decay controls *weight magnitude* directly. AdamW
> keeps those two jobs separate ($-\eta\lambda w_t$ applied outside the adaptive
> term) so that in a normalized network — where direction matters more than
> magnitude — shrinkage is uniform and predictable rather than rescaled by
> gradient statistics.

---
---

# Chapter 3: Diffusion sampling — DDPM, Spaced DDPM, DDIM

This chapter distinguishes two families of "skip-ahead" samplers that look
identical on a trajectory plot but arise from completely different reasoning: a
*shorter stochastic Markov chain* (Spaced DDPM) versus a *deterministic
change-of-variables* (DDIM).

## 3.1 Forward vs generation, and the DDPM chain

For diffusion, the key distinction is:

$$ 0\rightarrow T $$

is the forward noising process, and

$$ T\rightarrow0 $$

is generation. A standard DDPM has

$$ x_0\rightarrow x_1\rightarrow\cdots\rightarrow x_T $$

with

$$ \bar\alpha_t=\prod_{i=1}^t\alpha_i. $$

## 3.2 Collapsing Gaussian steps → Spaced DDPM

Many Gaussian forward steps can be collapsed because Gaussians compose. For
example,

$$ \frac{\bar\alpha_{400}}{\bar\alpha_{200}} = \alpha_{201}\cdots\alpha_{400} $$

is exactly the total signal retention from timestep 200 to 400. That lets Spaced
DDPM define a new shorter Markov chain using

$$ \alpha'_k = \frac{\bar\alpha_{t_k}} {\bar\alpha_{t_{k-1}}}, \qquad \beta'_k=1-\alpha'_k. $$

Then reverse sampling can genuinely jump

$$ x_{1000}\rightarrow x_{800}\rightarrow x_{600}\rightarrow\cdots $$

using the Gaussian posterior of that new shortened DDPM and fresh stochastic
noise.

## 3.3 DDIM: a deterministic trajectory between arbitrary noise levels

DDIM gets the same-looking jumps for a different reason. At $x_t$, predict
$\hat\epsilon$, infer

$$ \hat x_0 = \frac{x_t-\sqrt{1-\bar\alpha_t}\hat\epsilon} {\sqrt{\bar\alpha_t}}, $$

and then directly place the sample at an earlier noise level $s$:

$$ x_s = \sqrt{\bar\alpha_s}\hat x_0 + \sqrt{1-\bar\alpha_s}\hat\epsilon $$

for deterministic DDIM.

## 3.4 Spaced DDPM vs DDIM, and the modern picture

So both can internally use $\hat x_0$, but:

$$ \boxed{\text{Spaced DDPM = shorter stochastic Markov chain}} $$

whereas

$$ \boxed{\text{DDIM = deterministic/controlled trajectory between arbitrary noise levels}}. $$

And the modern broader picture is that the field has increasingly moved toward
latent autoencoders + Transformer backbones + diffusion/flow-matching or
rectified-flow objectives, with old-style Spaced DDPM being more historically
important than central to the newest systems.

> **Key takeaway.** Same jumps, different guarantees. Spaced DDPM builds a genuine
> shorter Markov chain ($\alpha'_k=\bar\alpha_{t_k}/\bar\alpha_{t_{k-1}}$) and
> still injects fresh noise each step. DDIM fixes an $\hat x_0$ estimate and
> re-places it at any noise level deterministically — one roll of the dice at
> $x_T$, then a fixed recipe.

---
---

# Chapter 4: The Diffusion Handbook (Parts I–X)

> **⚠️ Source not yet recovered — content pending.**
>
> `diffusion-handbook.pdf` is the project's 84-page reference (Parts I–X: the
> probabilistic core, training/sampling/distillation recipes, inference
> optimisation, real-time video, world models, evaluation, and a corrections
> log). It exists **only as a PDF** — a prior session searched the whole project
> and the home directory and found **no markdown/HTML/TeX source**. It cannot be
> copied in "word for word" until we either (a) install a PDF text tool
> (`poppler`) and extract/transcribe it, or (b) locate/re-supply its original
> source. Until then this chapter is a placeholder so the rest of the notebook is
> complete and the handbook is not silently dropped. **The PDF itself is
> untouched and safe.**

---
---

# Chapter 5: Image conditioning — vision encoder + image projector

Text conditioning answers "what should the model *make*?" with a caption. But a
huge amount of practice is conditioning on **another image**: "make it in *this*
style," "keep *this* person's face," "use *this* as a reference." This chapter
builds the single most common recipe for that — turning a reference image into a
handful of conditioning tokens the denoiser can attend to — and shows why it is
written the way the seed formula is written:

$$ I = P_{\rm img}\big(E_{\rm vision}(x_0)\big). $$

## 5.1 Two kinds of conditioning: semantic vs pixel-aligned

Before any formula, one distinction decides *everything* about how you wire an
image in. Ask: **do the conditioning pixels line up, cell-for-cell, with the
pixels I am generating?**

- **Pixel-aligned** — inpainting mask, a depth/edge map, a low-res image for
  super-resolution. Position $(i,j)$ of the condition means the same place as
  position $(i,j)$ of the output. The tensor's own indexing carries the
  correspondence, so the right move is to **concatenate on the channel axis** and
  let the first convolution read both at once. No learning of "where things go"
  is needed.
- **Semantic / non-aligned** — a style reference, an identity photo, "the vibe of
  this painting." There is *no* pixel correspondence: the reference face may be
  centered while the output face is off to the left. Concatenating by position
  would be meaningless. Instead you compress the reference into a small set of
  **content tokens** and let **cross-attention** decide, per output location,
  what to borrow.

The seed formula lives entirely in the **second** world. $I$ is a bag of
semantic tokens, not a spatial map.

## 5.2 Image conditioning as tokens: $I = P_{\rm img}(E_{\rm vision}(x_0))$

Read the formula right-to-left — it is a two-stage pipeline:

$$ x_0 \;\xrightarrow{\;E_{\rm vision}\;}\; f \;\xrightarrow{\;P_{\rm img}\;}\; I. $$

- $x_0$ — the **clean reference image** (not a noisy latent; see §5.3).
- $E_{\rm vision}$ — a **frozen, pretrained vision encoder**, typically a CLIP or
  DINO image tower. It maps the image to features $f$. Concretely a CLIP ViT-L/14
  gives you either a single pooled embedding ($f \in \mathbb{R}^{1024}$) or the
  full patch sequence (e.g. $f \in \mathbb{R}^{257 \times 1024}$ — a `[CLS]` token
  plus $16\times16$ patch tokens). It is frozen because it already knows "what
  images mean"; retraining it would waste that and risk collapse.
- $P_{\rm img}$ — a **small learned image projector**. Its whole job is to bridge
  the *domain gap*: $E_{\rm vision}$ lives in CLIP/DINO space, but the denoiser's
  cross-attention was built to consume **text-encoder** tokens of some width $d$.
  $P_{\rm img}$ maps vision features into that same $d$ and, usually, into a fixed
  small **number** of tokens.
- $I$ — the resulting **image conditioning tokens**, shape $(B,\,M,\,d)$ with $M$
  small (IP-Adapter's resampler famously produces $M=16$ or $64$). These are the
  key/value sequence the denoiser cross-attends to.

$P_{\rm img}$ is not always a bare linear layer. When $E_{\rm vision}$ emits a
long patch sequence, $P_{\rm img}$ is often a small **resampler / Perceiver-style
attention block** with $M$ learned query tokens:

```
# P_img as a learnable resampler (schematic)
q = learned_queries            # (M, d)      M ≪ 257
f = E_vision(x0)               # (257, 1024) frozen features
I = cross_attn(q, kv=proj(f))  # (M, d)      queries pull a fixed-size summary
```

So $P_{\rm img}$ does two things at once: **project** (width $1024 \to d$) and
**summarize** ($257 \to M$ tokens).

## 5.3 Why encode the *clean* image, and why a projector at all

Two design choices in the formula are easy to skip past.

**Why $x_0$ and not a noisy $x_t$?** The reference is a *fixed side input*, not
part of the trajectory being denoised. We want its full semantic content, so we
feed the clean image and encode it **once**, outside the sampling loop. Its
tokens $I$ are then reused unchanged at every timestep — cheap, and stable.

**Why $P_{\rm img}$ at all — why not feed $E_{\rm vision}(x_0)$ straight in?**
Two mismatches make that impossible:

1. **Width.** CLIP features are (say) 1024-d; the cross-attention projections
   $W_K, W_V$ expect width $d$ (the text-token width). A linear map is the minimum
   fix.
2. **Semantics/scale.** CLIP-space directions are not text-encoder-space
   directions, and their scale is different. A tiny trained projector aligns the
   two distributions so the frozen attention weights actually "understand" the
   injected tokens.

That is the whole reason the projector is a *learned* module wrapped around a
*frozen* encoder: freeze the expensive part that already works, train only the
thin adapter that translates it.

## 5.4 Where $I$ actually enters: decoupled cross-attention

Naively you could concatenate $I$ onto the text tokens and run one
cross-attention. In practice the strong recipe (IP-Adapter) keeps them
**separate** — *decoupled cross-attention* — adding a second attention that
shares the query but has its **own** $W_K', W_V'$ for the image tokens:

$$ \text{out} = \underbrace{\text{Attn}(Q,\,K_\text{txt},\,V_\text{txt})}_{\text{original, frozen}} \;+\; \lambda\,\underbrace{\text{Attn}(Q,\,K_\text{img},\,V_\text{img})}_{\text{new, trained}}, $$

with

$$ K_\text{img}=I\,W_K',\qquad V_\text{img}=I\,W_V'. $$

Why decouple? (i) It lets the base text-to-image model stay **frozen** — only
$W_K', W_V'$ (and $P_{\rm img}$) are trained, so the adapter is tiny and doesn't
degrade the original text behavior. (ii) The scalar $\lambda$ becomes a clean
**image-conditioning strength** knob at inference: $\lambda=0$ recovers the pure
text model, larger $\lambda$ leans harder on the reference. This is exactly the
"one vector or many / add a side stream" pattern generalized to a whole image.

## 5.5 Tokens vs channel-concat: choosing by whether the pixels line up

Tie §5.1 back to the two mechanisms so the decision is mechanical:

| Situation | Correspondence | Mechanism | Why |
|---|---|---|---|
| Inpaint / depth / super-res | pixel-aligned | **channel concat** into `conv_in` | indexing *is* the alignment; no cross-attn needed |
| Style / identity / reference | none | **tokens via $I=P_{\rm img}(E_{\rm vision}(x_0))$** + cross-attn | attention learns *what* to borrow, not *where* |

The failure mode of using the wrong one is instructive: channel-concat a style
reference and the model tries to copy it *positionally* (ghosting, mis-registered
content); tokenize a depth map and you throw away the precise geometry that only
survives in the spatial grid. Match the mechanism to the correspondence.

> **Key takeaway.** $I = P_{\rm img}(E_{\rm vision}(x_0))$ is the semantic-image
> conditioning recipe: a **frozen** vision encoder turns the clean reference into
> features, a **small trained projector/resampler** maps them to $M$ tokens of
> the denoiser's width, and those tokens enter through a **decoupled**
> cross-attention with its own $W_K',W_V'$ and a strength scalar $\lambda$. Use it
> only when the reference does **not** align pixel-for-pixel with the output — for
> aligned conditions, channel-concat and skip the encoder entirely.

---
---

# Chapter 6: Flow matching and few-step generators — FM → Consistency → FMM → AYF → MeanFlow → iMF

Diffusion sampling (Chapter 3) is slow because generation integrates an ODE/SDE
with many network evaluations. This chapter builds the modern line of work that
collapses that trajectory into **one or a few steps**, told as a single story:
flow matching gives the velocity field; consistency models, flow map matching,
and MeanFlow each learn a *different object* that lets you jump across time; and
AYF/iMF are the training-stability refinements that made those objects learnable
from scratch. The payoff for the rest of the notebook is a differentiable map
$\text{noise}\to\text{image}$ with a *short* computational graph — exactly what
Chapters 7–8 need for reward guidance.

## 6.0 One notation for the whole family

We use one convention throughout, which differs from the DDPM convention of
Chapter 3 (there $t=0$ was data, $t=T$ noise — same spirit, continuous here):

$$ t=0:\ \text{data},\qquad t=1:\ \text{noise}, $$

with $x\sim p_{\rm data}$ and $\epsilon\sim N(0,I)$. For flow maps,

$$ X_{s,t}(x_s)=x_t $$

reads "start from state $x_s$ at time $s$, return the state at time $t$."

## 6.1 Flow matching: a probability path from data to noise

The simplest straight-line interpolation between a data point and noise is

$$ x_t=(1-t)\,x + t\,\epsilon. $$

At the endpoints $x_0=x$ (data) and $x_1=\epsilon$ (noise). For a *fixed* clean
$x$, the interpolant is Gaussian:

$$ x_t\mid x \sim N\big((1-t)x,\; t^2 I\big), $$

so the marginal at time $t$ is a mixture of all those Gaussian clouds:

$$ p_t(y)=\int p_{\rm data}(x)\,N\big(y;(1-t)x,\,t^2 I\big)\,dx. $$

This Gaussian conditional-path construction is the general flow-matching
framework; different schedules recover diffusion-style paths as special cases.

## 6.2 Conditional velocity vs marginal velocity

Differentiate one sampled path:

$$ \dot x_t=\frac{d x_t}{dt}=\epsilon-x \;=:\; v_c, $$

the **conditional (per-sample) velocity**. It is *not* the deterministic marginal
field, because a single visible state $x_t=y$ can arise from many hidden pairs
$(x,\epsilon)$, each with a different $\epsilon-x$. The deterministic velocity
attached to the visible state must therefore average them:

$$ \boxed{\,v(y,t)=\mathbb E[\epsilon-x\mid x_t=y]\,}. $$

## 6.3 Why conditional flow matching works (the MSE argument)

We would like to regress onto the marginal field,

$$ L_{\rm FM}=\mathbb E\big\|v_\theta(x_t,t)-v(x_t,t)\big\|^2, $$

but $v(x_t,t)$ contains an inaccessible conditional expectation. Instead we
regress onto the *easy* per-sample target:

$$ L_{\rm CFM}=\mathbb E\big\|v_\theta(x_t,t)-(\epsilon-x)\big\|^2. $$

The basic MSE theorem $\arg\min_f \mathbb E\|f(X)-Y\|^2=\mathbb E[Y\mid X]$ gives

$$ v_\theta^\ast(y,t)=\mathbb E[\epsilon-x\mid x_t=y]=v(y,t). $$

So minimizing the conditional loss recovers the marginal field; the two losses
even share the same gradient in $\theta$. This is not merely a trick — the next
section shows the field it recovers genuinely transports $p_t$.

## 6.4 The continuity equation: why the ODE transports $p_t$

Take any smooth test function $\varphi:\mathbb R^D\to\mathbb R$. Along interpolant
trajectories,

$$ \frac{d}{dt}\varphi(x_t)=\nabla\varphi(x_t)^{\!\top}\dot x_t
\;\Rightarrow\;
\frac{d}{dt}\mathbb E[\varphi(x_t)]=\mathbb E\big[\nabla\varphi(x_t)^{\!\top}\dot x_t\big]. $$

Apply the tower rule and the definition $v(x_t,t)=\mathbb E[\dot x_t\mid x_t]$:

$$ \frac{d}{dt}\mathbb E[\varphi(x_t)]
=\mathbb E\big[\nabla\varphi(x_t)^{\!\top}v(x_t,t)\big]
=\int \nabla\varphi(y)^{\!\top}v(y,t)\,p_t(y)\,dy. $$

But also $\frac{d}{dt}\mathbb E[\varphi(x_t)]=\int\varphi(y)\,\partial_t p_t(y)\,dy$.
Integration by parts on the right, $\int\nabla\varphi^{\!\top}(p_t v)=-\int\varphi\,\nabla\!\cdot\!(p_t v)$, gives for arbitrary $\varphi$:

$$ \boxed{\,\partial_t p_t+\nabla\!\cdot\!(p_t v)=0\,}. $$

That is the continuity equation, so the deterministic ODE $\dot x_t=v(x_t,t)$
transports the same marginals $p_t$.

## 6.5 Straight interpolant trajectory vs probability-flow trajectory

This distinction is essential. The sampled straight line has velocity
$\epsilon-x$; the probability-flow ODE has velocity $\mathbb E[\epsilon-x\mid x_t]$.
In general

$$ \epsilon-x \;\neq\; v(x_t,t). $$

So the two share the same *marginal distribution* at every $t$ but *not* the same
individual trajectory: the sampled interpolants are straight, while the marginal
ODE trajectories are curved. That curvature is exactly why single-step Euler is
inaccurate and why few-step methods exist.

## 6.6 Sampling, and the motivation for few-step methods

With $v_\theta$ trained, draw $x_1\sim N(0,I)$ and integrate *backward* $1\to0$:

$$ x_0=x_1-\int_0^1 v_\theta(x_\tau,\tau)\,d\tau, \qquad x_{t-\Delta t}\approx x_t-\Delta t\,v_\theta(x_t,t). $$

If the trajectory curves, many evaluations are needed. Everything below is an
attempt to do this in one or a few network calls.

## 6.7 Consistency models: predict the endpoint directly

Instead of local velocity, predict the clean endpoint:

$$ f_\theta(x_t,t)\approx x_0. $$

The **consistency condition** is that all points on one trajectory map to the
same endpoint: $f(x_s,s)=f(x_t,t)=x_0$. The boundary condition $f(x_0,0)=x_0$ is
baked in architecturally with skip/output coefficients,

$$ f_\theta(x_t,t)=c_{\rm skip}(t)\,x_t+c_{\rm out}(t)\,F_\theta(x_t,t), \qquad c_{\rm skip}(0)=1,\; c_{\rm out}(0)=0, $$

so $f_\theta(x_0,0)=x_0$ automatically.

## 6.8 Consistency distillation and consistency training

**Distillation** uses a pretrained teacher ODE. Pick adjacent times $t_{n+1}>t_n$,
take a noisy $x_{t_{n+1}}$, run one small teacher step $x_{t_{n+1}}\to\hat x_{t_n}$,
and train the two to agree on the endpoint:

$$ L_{\rm CD}=d\big(f_\theta(x_{t_{n+1}},t_{n+1}),\,f_{\theta^-}(\hat x_{t_n},t_n)\big), $$

where $\theta^-$ is usually an EMA target. **Training from scratch** (no teacher)
imposes the same condition $f_\theta(x_t,t)\approx f_{\theta^-}(x_s,s)$ but must
construct good same-trajectory pairs from the forward corruption process alone —
fragile, hence the carefully designed discretization curricula. One-step
sampling is $x_0=f_\theta(x_1,1)$; multistep re-noises and reapplies, which can
reintroduce endpoint error.

## 6.9 Flow map matching: the two-time solution operator

Consistency models only learn a map to *one* distinguished endpoint. Flow map
matching (FMM) generalizes to arbitrary start/destination times:

$$ X_\theta(x_s,s,t)\approx X_{s,t}(x_s)=x_t. $$

The exact map satisfies $X_{s,s}(x)=x$, enforced by the parameterization

$$ X_\theta(x,s,t)=x+(t-s)\,F_\theta(x,s,t)\;\Rightarrow\; X_\theta(x,s,s)=x. $$

FMM admits both teacher-distillation and direct-from-scratch training, and lets
you pick the step count *after* training.

## 6.10 The Lagrangian identity and FMM-LMD

Fix the start $(x_s,s)$ and vary the destination $t$. Then $y(t)=X_{s,t}(x_s)$ is
the ODE trajectory itself, so

$$ \boxed{\,\partial_t X_{s,t}(x_s)=v\big(X_{s,t}(x_s),t\big)\,}. $$

With a pretrained teacher $v_\phi$, the **Lagrangian map distillation** residual
and loss are

$$ r_{\rm LMD}=\partial_t X_\theta(x_s,s,t)-v_\phi\big(X_\theta(x_s,s,t),t\big), \qquad L_{\rm FMM\text{-}LMD}=\mathbb E\|r_{\rm LMD}\|^2. $$

Procedure: sample $(x,\epsilon,s,t)$, form $x_s=I_s$, push through $X_\theta$,
compute $\partial_t X_\theta$ and the teacher velocity at the predicted
destination, and MSE them.

## 6.11 The Eulerian identity and FMM-EMD

Now fix the destination $t$ and slide the *start* along one teacher trajectory.
Define $g(\tau)=X_{\tau,t}(x_\tau)$. Every start lies on the same trajectory with
the same destination, so $g(\tau)=x_t$ is constant, $dg/d\tau=0$. The chain rule
$\partial_s X+J_x X\,\dot x_\tau=0$ with $\dot x_\tau=v(x_\tau,\tau)$ gives the
**Eulerian identity**

$$ \boxed{\,\partial_s X+J_x X\,v=0\,}. $$

The **Eulerian map distillation** residual and loss:

$$ r_{\rm EMD}=\partial_s X_\theta+J_x X_\theta\,v_s, \qquad L_{\rm FMM\text{-}EMD}=\mathbb E\|r_{\rm EMD}\|^2. $$

## 6.12 The JVP tangent $(v_s,1,0)$, and why it is expensive

The network input is $u=(x_s,s,t)$. To move the start along the teacher
trajectory, perturb $x_s(\delta)=x_s+\delta v_s$, $s(\delta)=s+\delta$,
$t(\delta)=t$ — tangent $d=(v_s,1,0)$. A single **Jacobian-vector product**
delivers the Eulerian residual:

$$ J_u X_\theta\,(v_s,1,0)=J_x X_\theta\,v_s+\partial_s X_\theta=r_{\rm EMD}. $$

The catch for FMM: the loss $\|r_\theta\|^2$ has gradient
$\nabla_\theta L=2(\partial r_\theta/\partial\theta)^{\!\top}r_\theta$, and
$r_\theta$ *already* contains first derivatives of $X_\theta$. So backprop needs
mixed second derivatives $\partial^2 X/\partial\theta\partial x$,
$\partial^2 X/\partial\theta\partial s$ (and $\partial^2 X/\partial\theta\partial t$
for LMD). The JVP gets the first derivative cheaply, but differentiating through
the JVP is still higher-order — the cost AYF is designed to avoid.

## 6.13 Direct FMM from scratch: cycle + dynamics

With no teacher, use the stochastic interpolant $I_t$ and its sample velocity
$\dot I_t$. Naïvely training $\partial_t X(I_s,s,t)\approx\dot I_t$ fails: it
learns the conditional-mean/denoising map $\mathbb E[I_t\mid I_s]$, not the
deterministic probability-flow map. The fix pairs a **cycle** constraint with a
**dynamics** constraint. Map back then forward,

$$ y_s=X_\theta(I_t,t,s),\qquad \hat I_t=X_\theta(y_s,s,t), $$

and combine

$$ L_{\rm cycle}=\|\hat I_t-I_t\|^2,\quad L_{\rm dyn}=\|\partial_t X_\theta(y_s,s,t)-\dot I_t\|^2,\quad L_{\rm direct}=\mathbb E[L_{\rm cycle}+L_{\rm dyn}]. $$

The cycle enforces forward/backward trajectory correspondence; the dynamics term
forces the correct marginal velocity in expectation.

## 6.14 AYF: stop-gradient the residual, use it as a direction

Align Your Flow (AYF) keeps the same flow-map geometry but changes the
optimization: **measure the differential residual, stop-gradient it, and use it
as a first-order training direction** — avoiding backprop through the JVP.

**AYF-EMD.** Let $A=X_\theta(x_s,s,t)$ and take a tiny teacher step at the start,
$s'=s+\delta$, $x_{s'}=x_s+\delta v_s$, giving the shorter map
$B=X_{\theta^-}(x_{s'},s',t)$. The exact map has $A=B$, and Taylor expansion gives
$B-A=\delta\,r_{\rm EMD}+O(\delta^2)$. The one-sided loss
$L_\delta=\tfrac12\|A-\operatorname{sg}(B)\|^2$ has gradient
$\nabla_\theta L_\delta\approx-\delta\,(\partial A/\partial\theta)^{\!\top}r_{\rm EMD}$ —
needing the *numerical* $r_{\rm EMD}$ (one JVP, detached), not $\partial r_{\rm EMD}/\partial\theta$.

**AYF-LMD.** Let $A=X(x_s,s,t)$ and $B=X(x_s,s,t-\delta)=A-\delta\partial_t X$.
Take the remaining tiny teacher step $T=B+\delta v_\phi(B,t-\delta)$; smoothness
gives $A-T=\delta\,r_{\rm LMD}+O(\delta^2)$, and the one-sided loss has gradient
$\nabla_\theta L\approx\delta\,(\partial A/\partial\theta)^{\!\top}r_{\rm LMD}$.

So FMM vs AYF is the same fixed point $r=0$, different optimization:

$$ \text{FMM: } \nabla_\theta\|r\|^2 = J_\theta r^{\!\top} r \qquad\text{vs}\qquad \text{AYF: } r^-=\operatorname{sg}(r),\;\; \nabla_\theta L\sim J_\theta X^{\!\top} r^-. $$

## 6.15 MeanFlow: learn the average velocity

MeanFlow learns neither local velocity nor an endpoint, but the **average
velocity over an interval**:

$$ u(z_t,r,t)=\frac1{t-r}\int_r^t v(z_\tau,\tau)\,d\tau. $$

Because $z_t-z_r=\int_r^t v\,d\tau$, one average-velocity prediction jumps the
whole interval:

$$ z_r=z_t-(t-r)\,u(z_t,r,t), \qquad\text{one-step: } z_0=z_1-u(z_1,0,1). $$

## 6.16 The MeanFlow identity and its JVP target

Multiply out $(t-r)u=\int_r^t v\,d\tau$ and differentiate in $t$ (holding $r$). The
fundamental theorem gives $v$ on the right; the product rule gives
$u+(t-r)\,du/dt$ on the left:

$$ \boxed{\,v=u+(t-r)\frac{du}{dt}\,}, \qquad\text{i.e.}\qquad u=v-(t-r)\frac{du}{dt}. $$

The total derivative along the trajectory is
$\frac{du}{dt}=J_z u\,v+\partial_t u$, so the JVP tangent is $(v,0,1)$. Since the
true $v$ is unavailable, **original MeanFlow** substitutes the conditional
$v_c=\epsilon-x$, computes
$\dot u_\theta=\mathrm{JVP}(u_\theta;(v_c,0,1))$, forms the target
$u_{\rm tgt}=v_c-(t-r)\dot u_\theta$, and trains

$$ L_{\rm MF}=\mathbb E\|u_\theta-\operatorname{sg}(u_{\rm tgt})\|^2. $$

The stop-gradient prevents second-order differentiation through the JVP. Note the
exact bridge to FMM: $X_{t,r}(z_t)=z_t-(t-r)u(z_t,r,t)$ — average velocity is just
displacement normalized by interval length.

## 6.17 iMF: a network-independent, guidance-flexible target

Improved MeanFlow (iMF) fixes two problems.

**Problem 1 — the target depends on the network.** $u_{\rm tgt}$ contains
$u_\theta$ (via its JVP), so you train $u_\theta$ against a moving,
self-referential target. Worse, the JVP uses the high-variance conditional
velocity $v_c$ where theory wants the marginal $v$, and the Jacobian magnifies
that variance.

**Fix, step 1 — read the identity as a $v$-loss.** Rearranging
$v=u+(t-r)\,du/dt$, define the compound predictor

$$ V_\theta=u_\theta+(t-r)\operatorname{sg}\!\Big[\tfrac{du_\theta}{dt}\Big], \qquad L=\mathbb E\|V_\theta-v_c\|^2. $$

This is MeanFlow viewed backwards: a flow-matching $v$-loss reparameterized by
$u_\theta$.

**Fix, step 2 — use a marginal-velocity estimate as the JVP tangent.** The tangent
should be $(v,0,1)$, not $(v_c,0,1)$. iMF estimates $v$ from the model itself by
collapsing the interval,

$$ v_\theta(z_t,t)=u_\theta(z_t,t,t) \quad\text{since}\quad \lim_{r\to t}u(z_t,r,t)=v(z_t,t) $$

(or an auxiliary velocity head). Then
$\dot u_\theta=\mathrm{JVP}(u_\theta;(v_\theta,0,1))$,
$V_\theta=u_\theta+(t-r)\operatorname{sg}(\dot u_\theta)$, and

$$ L_{\rm iMF}=\mathbb E\|V_\theta-(\epsilon-x)\|^2. $$

Now the *prediction* depends only on the model's own marginal-velocity estimate,
while the conditional $\epsilon-x$ stays on the right where MSE marginalizes it —
much more stable training.

**Fix 2 — guidance flexibility.** Original MeanFlow can bake CFG into the average
velocity (keeping one NFE) but must fix the CFG scale at *training* time. iMF
instead conditions the model, $u_\theta(z_t,r,t,c,\omega,\dots)$, on the guidance
strength $\omega$ (and optionally a CFG time interval), so one trained one-step
model can choose $\omega$ at inference.

## 6.18 The unifying view: what object does the network learn?

Every method in this chapter answers one question differently:

$$ \text{FM: } v(x_t,t)=\text{instantaneous velocity} $$
$$ \text{Consistency: } f(x_t,t)=\text{endpoint} $$
$$ \text{FMM: } X(x_s,s,t)=\text{arbitrary finite-time destination} $$
$$ \text{MeanFlow: } u(x_t,r,t)=\text{average velocity over an interval} $$

and the last two are tied by $X_{t,r}(x_t)=x_t-(t-r)\,u(x_t,r,t)$. FMM/AYF ask
how to learn the *map* robustly; MeanFlow/iMF ask how to learn its *normalized
displacement* robustly. All of them ultimately hand you a differentiable
$\text{noise}\to\text{image}$ map — the object Chapters 7–8 exploit.

> **Key takeaway.** Flow matching learns the marginal velocity
> $v=\mathbb E[\epsilon-x\mid x_t]$ by regressing on the cheap conditional target
> $\epsilon-x$ (MSE recovers the conditional mean; the continuity equation
> guarantees it transports $p_t$). The sampled interpolants are *straight* but the
> probability-flow trajectory is *curved*, which is why one Euler step is wrong
> and few-step methods exist. Consistency models learn the endpoint, FMM the
> two-time map $X_{s,t}$, MeanFlow the average velocity $u$ (with
> $X_{t,r}=x_t-(t-r)u$). The training-stability story is the stop-gradient:
> FMM minimizes $\|r\|^2$ (needs higher-order backprop through a JVP), while AYF
> and MeanFlow/iMF detach the residual and use it as a first-order direction —
> and iMF further replaces the high-variance $v_c$ in the JVP with the model's own
> marginal estimate $v_\theta=u_\theta(z_t,t,t)$.

---
---

# Chapter 7: Guidance — tilting a generative prior toward a reward

Chapters 1–6 build generators that sample from a learned prior $p_{\rm gen}(x)$.
This chapter asks the orthogonal question: given a *frozen* prior and a reward
$R(x)$ (a classifier logit, an aesthetic score, later a brain-activation
predictor), how do we bias generation toward high reward **without destroying the
naturalness the prior provides**? The whole chapter is organized around one
target distribution and the many ways to approximate it — from training-free
gradient guidance to fine-tuning. It is the bridge from "how to generate" to the
fMRI application in Chapter 8.

## 7.1 The distribution-level goal: reward minus KL

The principled objective trades reward against staying close to the prior:

$$ \max_q\; \mathbb E_{x\sim q}[R(x)] - \beta\,\mathrm{KL}\big(q\,\|\,p_{\rm gen}\big). $$

The first term wants high reward; the KL term says *do not drift away from the
natural images the generator produces*. The temperature $\beta$ sets the
trade-off.

## 7.2 The optimal tilted distribution $q^\ast\propto p_{\rm gen}e^{R/\beta}$

Expand the objective and add a normalization multiplier $\lambda$:

$$ F=\int q(x)R(x)\,dx-\beta\int q(x)\log\frac{q(x)}{p_{\rm gen}(x)}\,dx+\lambda\Big(\int q(x)\,dx-1\Big). $$

The functional derivative is

$$ \frac{\delta F}{\delta q(x)}=R(x)-\beta\Big[\log\frac{q(x)}{p_{\rm gen}(x)}+1\Big]+\lambda. $$

Setting it to zero gives $\log\frac{q(x)}{p_{\rm gen}(x)}=\frac{R(x)}{\beta}+\text{const}$,
hence the **exponentially tilted** (Gibbs) distribution

$$ \boxed{\,q^\ast(x)\propto p_{\rm gen}(x)\,e^{R(x)/\beta}\,}. $$

Every method below is an approximate sampler or optimizer for this object:
reweight the prior by $e^{R/\beta}$ — strongly if $\beta$ is small, gently if
$\beta$ is large.

## 7.3 Classifier guidance and CFG

For conditional generation, classifier guidance adds the gradient of a classifier
log-likelihood. By Bayes,
$\log p(x_t\mid c)=\log p(x_t)+\log p(c\mid x_t)+C$, so

$$ \nabla_x\log p(x_t\mid c)=\nabla_x\log p(x_t)+\nabla_x\log p(c\mid x_t). $$

**Classifier-free guidance (CFG)** avoids a separate classifier by combining the
model's conditional and unconditional predictions, in velocity form:

$$ v_{\rm CFG}=v_{\rm uncond}+\omega\,(v_{\rm cond}-v_{\rm uncond}). $$

*Pros:* strong semantic control, no external differentiable reward. *Cons:*
usually two network evaluations per step (unless distilled/amortized — cf. iMF
§6.17), and large $\omega$ lowers diversity.

## 7.4 Universal guidance: reward on the predicted clean image

For an *arbitrary* differentiable reward $R$, guide at each diffusion step through
the model's predicted clean image $\hat x_0(x_t)$:

$$ g_t=\nabla_{x_t}R\big(\hat x_0(x_t)\big)=J_{\hat x_0}(x_t)^{\!\top}\,\nabla_{\hat x_0}R, $$

and nudge the denoising direction: $\text{base direction}+\lambda_t\,g_t$.
Universal Guidance shows this works for any differentiable guidance function with
no retraining. *Pros:* training-free, arbitrary targets. *Cons:* an extra backward
pass through reward + $\hat x_0$ at many steps; strong gradients can exploit the
reward network.

## 7.5 Manifold-preserving guidance (MPGD)

Naïve pixel-space gradient ascent pushes images **off the natural-image
manifold**: $R(x)$ goes up but the image looks wrong (reward hacking). MPGD
constrains guidance to directions the generator's geometry can represent. If a
decoder defines the manifold $x=D(z)$, apply reward gradients through the latent:

$$ \nabla_z R\big(D(z)\big)=J_D(z)^{\!\top}\nabla_x R, $$

rather than arbitrary pixel directions. *Pros:* less off-manifold drift, more
naturalistic samples. *Cons:* the manifold caps what guidance can achieve, and
results depend on the autoencoder's quality.

## 7.6 Optimizing the starting noise

For a frozen generator $x=G(\epsilon)$, search for noise that yields high reward:

$$ \max_\epsilon\; R\big(G(\epsilon)\big)-\tfrac{\lambda}{2}\|\epsilon\|^2, \qquad \nabla_\epsilon R=J_G(\epsilon)^{\!\top}\nabla_x R. $$

*Pros:* no fine-tuning; optimizes the true terminal reward. *Cons:* every step
differentiates through the whole generator; local minima; $\epsilon$ can drift to
atypical regions; reward hacking.

## 7.7 Fine-tuning the generator (AlignProp)

Amortize the search by training the generator itself:

$$ \max_\theta\; \mathbb E_\epsilon\big[R(G_\theta(\epsilon))\big]-\beta\,D\big(p_\theta\,\|\,p_{\rm base}\big), \qquad \nabla_\theta R=J_\theta G_\theta^{\!\top}\nabla_x R. $$

AlignProp backpropagates reward through diffusion sampling to fine-tune
text-to-image models. *Pros:* amortized — every future sample benefits. *Cons:*
expensive, prone to reward hacking and mode collapse; needs strong regularization.

## 7.8 Flow-map terminal guidance: a short backprop graph

This is where Chapter 6 pays off. With a one/few-step flow map $x_0=X_\theta(x_t,t,0)$,
the reward gradient is one backward pass through a *short* graph:

$$ \nabla_{x_t}R\big(X_\theta(x_t,t,0)\big)=J_{x_t}X_\theta^{\!\top}\,\nabla_{x_0}R. $$

Compared with differentiating through 50 diffusion steps, the graph is dramatically
shorter, so optimizing $x_t$ or the initial noise $x_1$ against a *terminal*
reward is far cheaper. *Pros:* true terminal reward, shallow backprop, fast
many-seed search. *Cons:* quality is bounded by the accuracy of the one/few-step
map; its natural-image distribution may be narrower than a strong many-step model's.

> **Key takeaway.** All reward guidance approximates the tilted distribution
> $q^\ast(x)\propto p_{\rm gen}(x)\,e^{R(x)/\beta}$ — reweight the prior by the
> reward, with $\beta$ setting how hard. The methods trade off *where* the
> optimization lives and *how long* the backprop graph is: CFG/classifier
> guidance (built-in, cheap, semantic only); Universal Guidance (training-free,
> per-step reward backprop through $\hat x_0$); MPGD (constrain to the manifold to
> resist reward hacking); noise optimization and AlignProp (per-sample vs
> amortized, both differentiate the full generator); and flow-map terminal
> guidance, which uses a one-step map to make $\nabla_{\rm noise}R$ a single short
> backward pass. The recurring enemy is **reward hacking** — a high score that
> reflects an off-manifold exploit of the reward model, not a genuinely good image.

---
---

# Chapter 8: Application — maximizing fMRI ROI activation with generative priors

This chapter instantiates the guidance machinery of Chapter 7 for a concrete
neuroscience goal: **synthesize images that drive a target brain region**. The
reward is a differentiable fMRI *encoding model* that predicts voxel responses
from an image; the generative prior keeps those images natural. We work through
the whole method ladder — training-free per-step guidance (BrainDiVE), specificity
objectives, flow-map terminal optimization, and a distribution-level formulation —
and end on the point that matters most in practice: the real adversary is not the
sampler but **reward hacking of the encoder**.

## 8.1 The ROI reward from a differentiable brain encoder

Let a differentiable encoder predict $V$ voxel responses from image $x$:

$$ E_{\rm brain}(x)=\hat r(x)\in\mathbb R^V. $$

For a target ROI $T\subset\{1,\dots,V\}$ the basic reward is the mean predicted
response over the ROI,

$$ A_T(x)=\frac1{|T|}\sum_{v\in T}\hat r_v(x), \qquad R(x)=A_T(x). $$

BrainDiVE is exactly this idea: a voxel-wise fMRI encoder (OpenCLIP-based) on top
of latent diffusion (Stable Diffusion), averaging ROI activations and
backpropagating their gradient through the predicted image into the diffusion
process.

## 8.2 Method A — BrainDiVE-style step-by-step diffusion guidance

This is Universal Guidance (§7.4) with $R=A_T$. At latent $z_t$, form the
predicted clean image $\hat x_0(z_t)$, run the encoder, and chain the gradient
back:

$$ g_t=\nabla_{z_t}A_T\big(\hat x_0(z_t)\big) =J_{\hat x_0}(z_t)^{\!\top}\,J_{E_{\rm brain}}(\hat x_0)^{\!\top}\,\nabla_{\hat r}A_T, $$

then modify the diffusion step with $g_t$. *Pros:* generator frozen, strong
natural-image prior, trivial to swap ROI. *Cons:* reward + backprop at many steps
(slow); early noisy $\hat x_0$ give imperfect gradients; the encoder can be
exploited.

## 8.3 Method B — specificity: "X but not Y"

Maximizing $A_T$ alone can produce globally hyper-activating images that light up
*everything*. For interpretable, **selective** results, subtract a control:

$$ R(x)=A_T(x)-\lambda\,A_C(x), $$

e.g. "food ROI but not face ROI": $R=A_{\rm food}-\lambda A_{\rm face}$. Variants
compare the target to all non-target regions or to the hardest competitor:

$$ R(x)=A_T(x)-\lambda\,\frac1K\sum_{k\neq T}A_k(x), \qquad R(x)=A_T(x)-\lambda\,\max_{k\neq T}A_k(x). $$

This yields *selectivity*, not generic high activation — the scientifically
meaningful quantity.

## 8.4 Normalizing voxel responses

Voxels differ in scale, so raw means are dominated by high-variance voxels.
Standardize first,

$$ z_v(x)=\frac{\hat r_v(x)-\mu_v}{\sigma_v}, \qquad A_T(x)=\frac1{|T|}\sum_{v\in T}z_v(x), $$

and optionally weight by encoding reliability $w_v$ (e.g. held-out encoding
correlation):

$$ A_T(x)=\frac{\sum_{v\in T}w_v\,z_v(x)}{\sum_{v\in T}w_v}. $$

## 8.5 Methods C–F — manifold guidance, noise optimization, flow-map, LoRA

These transplant §7.5–7.8 directly, trading cost against robustness:

- **C — Manifold-preserving ROI guidance (cf. §7.5).** Optimize through the
  generator latent, $\nabla_z A_T(D(z))=J_D(z)^{\!\top}\nabla_x A_T$, instead of
  raw pixels. Less encoder-adversarial nonsense, more naturalistic images; but may
  suppress genuine-but-unusual high-activation stimuli.
- **D — Optimize initial noise (cf. §7.6).** Freeze $G$ and solve
  $\epsilon^\ast=\arg\max_\epsilon[A_T(G(\epsilon))-\alpha A_C(G(\epsilon))-\lambda\|\epsilon\|^2]$
  with $\nabla_\epsilon R=J_G^{\!\top}J_E^{\!\top}\nabla_{\hat r}R$; many random
  starts give diverse optima. Exact terminal reward, frozen generator, but
  expensive per iteration and prone to overfitting the encoder.
- **E — Flow-map / MeanFlow ROI optimization (cf. §7.8).** With a one-step map
  $x_0=X_\theta(\epsilon,1,0)$ or MeanFlow $x_0=\epsilon-u_\theta(\epsilon,0,1)$,
  $\nabla_\epsilon R=J_\epsilon X_\theta^{\!\top}\nabla_{x_0}A_T$ is one short
  backward pass — ideal for fast many-seed discovery. Quality is bounded by the
  one-step map's fidelity.
- **F — Fine-tune a LoRA for an ROI (cf. §7.7).** Train adapters with
  $L(\theta)=-\mathbb E_\epsilon[A_T(G_\theta(\epsilon))]+\beta L_{\rm prior}+\gamma L_{\rm diversity}$
  (or the specificity form). Cheap generation afterward, but strong reward-hacking
  risk and must be re-trained per objective unless conditioned.

## 8.6 Method G — optimize a distribution, not a single image

The most principled scientific formulation is the tilted distribution of §7.2 with
$R=A_T$ (or its specificity form):

$$ q_T^\ast(x)\propto p_{\rm natural}(x)\,\exp\!\Big[\tfrac{A_T(x)-\lambda A_C(x)}{\beta}\Big]. $$

The message: *don't ask for one maximally activating image; ask for a
natural-image distribution tilted toward selective ROI activation.* Single-image
activation maximization is notorious for producing adversarial, unnatural stimuli;
the distribution view keeps the prior in control.

## 8.7 The real adversary: encoder reward hacking

This may matter more than the choice of sampler. An encoder $E_{\rm brain}$ trained
on NSD images can output *falsely huge* activations off its training manifold — so
a high predicted reward does **not** imply genuine cortical activation. A robust
objective therefore combines selectivity, an OOD/naturalness penalty, and a
diversity term:

$$ R(x)=A_T(x)-\lambda_{\rm control}A_C(x)-\lambda_{\rm OOD}\,D_{\rm natural}(x)+\lambda_{\rm div}\,D_{\rm diversity}(x). $$

Crucially, **validation must be independent of the optimization encoder**:
optimize with $E_1$, validate with a separately trained $E_2$, and ideally confirm
with real human fMRI. BrainDiVE itself validates generated preferences with
independent semantic/human analyses rather than trusting the encoder score alone.

## 8.8 A three-level plan, and the master gradient

A sensible progression for this project:

1. **Baseline — reproduce BrainDiVE-style per-step guidance (Method A).** Confirms
   the ROI encoder and reward work under an already-published procedure.
2. **Better optimization — flow-map / MeanFlow terminal search (Method E):**
   $\epsilon^\ast=\arg\max_\epsilon R\big(X_{1,0}(\epsilon)\big)$. Tests whether a
   one-step map gives better terminal-reward gradients than per-step guidance.
3. **Scientific version — selective, regularized, distribution-level reward
   (Methods B/G):** $R(x)=A_T(x)-\lambda A_{\rm controls}(x)-\gamma D_{\rm OOD}(x)$,
   evaluated across independent encoders and, if possible, a new fMRI experiment.

Every method here is one differentiable chain $\text{noise}\to\text{natural image}\to\text{brain activation}$,
so the master gradient is always

$$ \boxed{\,\nabla_{\rm noise}A_T=J_{\rm generator}^{\!\top}\,J_{\rm brain}^{\!\top}\,\nabla_{\rm ROI}A_T\,}. $$

The methodological battle — the whole arc of Chapters 6–8 — is about making that
**generator Jacobian** accurate, cheap (few-step, §6), natural-image-preserving
(manifold/KL, §7), and resistant to reward hacking (§8.7).

> **Key takeaway.** Driving a brain ROI is reward guidance (Chapter 7) with
> $R(x)=A_T(x)$ from a differentiable fMRI encoder, under a natural-image prior
> (Chapter 6). The reward must be **selective** ($A_T-\lambda A_C$), **normalized**
> across voxels, and **regularized** against OOD exploitation — because the real
> failure mode is the encoder reporting huge activations for unnatural images, not
> the sampler. Few-step flow maps (§6) make the terminal gradient
> $\nabla_\epsilon R=J_\epsilon X_\theta^{\!\top}\nabla_{x_0}A_T$ a single short
> backward pass, so the whole stack reduces to one chain
> $\nabla_{\rm noise}A_T=J_{\rm generator}^{\!\top}J_{\rm brain}^{\!\top}\nabla_{\rm ROI}A_T$;
> always validate with an independent encoder (ideally real fMRI), never the one
> you optimized against.

---
---

# Chapter 9: MeanFlow and iMF in depth — moving targets, JVP noise, and guidance intervals

Chapter 6 gave the *shape* of MeanFlow and iMF: learn the average velocity $u$,
and let iMF reverse the MeanFlow identity into a $v$-loss. This chapter opens the
hood on **why** that reversal matters, and on the guidance machinery that makes a
one-step model controllable. Three threads run through it: (1) stop-gradient
freezes the target *within* an update but not *across* updates, so original
MeanFlow regresses toward a **moving target**; (2) the conditional label $v_c$ is
tolerable as a regression *label* but harmful as a JVP *tangent*, which the
Jacobian's singular directions can amplify; and (3) a one-step model can still
honor a continuous guidance schedule $(\omega,t_{\min},t_{\max})$ because it learns
the *integral* of a virtual guided flow, not the flow itself. All of it reuses the
notation of Chapter 6: $z_t=(1-t)x+t\epsilon$, $v_c=\epsilon-x$, $\Delta=t-r$.

## 9.1 The moving-target problem: stop-gradient ≠ fixed target

Original MeanFlow trains $u_\theta$ toward $u_{\rm tgt}=v_c-\Delta\,\dot u_\theta$
with a stop-gradient on the target. Stop-gradient does exactly one thing: it
blocks differentiation *through* the target during a single optimizer step, so you
never backprop through $J_z u_\theta$ (which would need the second derivative
$\partial^2 u_\theta/\partial\theta\,\partial z$). But it does **not** freeze the
target across steps. At step $k$ the target is

$$ u_{\rm tgt}^{(k)}=v_c-\Delta\,\dot u_{\theta_k}, $$

and after the update $\theta_k\to\theta_{k+1}$ you recompute
$u_{\rm tgt}^{(k+1)}=v_c-\Delta\,\dot u_{\theta_{k+1}}$. So $u_\theta$ is chasing a
target whose conditional mean $\mathbb E[v_c-\Delta\dot u_{\theta_k}\mid z_t,r,t]$
*itself drifts as $\theta_k$ drifts* — exactly the bootstrapped teacher/student
situation of RL value targets. This moving-target instability is iMF's explicit
motivation for the $v$-loss reformulation. Contrast the population optima:

$$ \text{iMF: } V_\theta\to\mathbb E[v_c\mid z_t,t]=v(z_t,t) \quad\text{(fixed, data-defined)}; $$
$$ \text{MF: } u_\theta\to\mathbb E[v_c-\Delta\dot u_{\theta_k}\mid z_t,r,t] \quad\text{(moves with }\theta_k). $$

## 9.2 Conditional and unconditional FM share the label $\epsilon-x$

A point worth stating plainly: the *raw* label does not change between conditional
and unconditional training. With class/context $c$, feeding the network
$(z_t,t,c)$ makes the MSE optimum

$$ \mathbb E[v_c\mid z_t,t,c]=v_{\rm cond}(z_t,t,c), $$

and feeding $(z_t,t,\varnothing)$ makes it
$\mathbb E[v_c\mid z_t,t]=v_{\rm uncond}(z_t,t)$. The algebraic target is
$v_c=\epsilon-x$ either way; what changes is *what the predictor is conditioned
on*. This is the hook that lets a single network supply both fields for CFG (§9.8).

## 9.3 Second derivatives are not inherently noisy

It is tempting to justify stop-gradient by "second derivatives are noisy," but
there is no such general law. For $f(z)=z^2$, $f'(z)=2z$ and $f''(z)=2$ — the
second derivative is perfectly stable. The real issue is *sensitivity*: higher
derivatives expose higher-order sensitivity. For $f(z)=\sin(100z)$,

$$ f'(z)=100\cos(100z),\qquad f''(z)=-10^4\sin(100z), $$

so a tiny change in $z$ swings the gradient enormously. A second derivative
measures *how quickly the first derivative itself changes*. Large networks mix
flat and sharply curved directions, so avoiding unnecessary higher-order gradients
is attractive for cost and numerics — but the headline reason to prefer iMF is the
moving target (§9.1) and the tangent noise (§9.4), not a blanket "curvature is
noisy" claim.

## 9.4 Noisy $v_c$ *inside* the JVP: $J\eta$ and its covariance

Decompose the conditional label into the true field plus zero-mean noise:

$$ v_c=v+\eta,\qquad \mathbb E[\eta\mid z]=0. $$

Original MeanFlow inserts this *noisy sample* into the JVP tangent:

$$ J_z u_\theta\,v_c=J_z u_\theta\,v+J_z u_\theta\,\eta. $$

The stray term $J\eta$ still has zero conditional mean (if $J$ is fixed given $z$),
but its covariance is reshaped by the Jacobian:

$$ \operatorname{Cov}(J\eta)=J\,\Sigma_\eta\,J^{\!\top}. $$

So the Jacobian can *amplify* some noise components and *suppress* others. To see
exactly which, read off its singular directions.

## 9.5 The Jacobian SVD: which directions amplify noise

Take the SVD of $J:\mathbb R^n\to\mathbb R^m$,

$$ J=U\Sigma V^{\!\top}, $$

where the columns $v_1,\dots,v_n$ of $V$ are an orthonormal basis of the **input**
space, the columns $u_1,\dots,u_m$ of $U$ an orthonormal basis of the **output**
space, and there are only $\min(m,n)$ singular values, at most
$\operatorname{rank}(J)$ nonzero. (These $u_i,v_i$ are SVD notation, unrelated to
MeanFlow's $u,v$.) Each right-singular vector maps to its partner:

$$ Jv_i=U\Sigma V^{\!\top}v_i=U\Sigma e_i=\sigma_i u_i, \qquad\text{i.e. } v_i\xrightarrow{J}\sigma_i u_i. $$

Any input decomposes as $x=\sum_i a_i v_i$ (since $V$ is orthogonal), so

$$ Jx=\sum_i a_i\sigma_i u_i. $$

The map (1) decomposes into input directions $v_i$, (2) stretches each by
$\sigma_i$, (3) re-expresses it in output direction $u_i$. A direction with
$\sigma_i=10$ grows amplitude $10\times$ and **variance $100\times$**; a direction
with $\sigma_i=0.1$ is suppressed. So the honest statement is:

$$ \boxed{\text{Jacobians don't uniformly amplify noise; they stretch some directions and shrink others.}} $$

That is why noise injected as a JVP tangent is risky in a way a plain label is not.

## 9.6 SVD vs PCA

These are easy to conflate. PCA asks *which directions in a dataset carry the most
variance*; the SVD of a Jacobian asks *which input directions this map stretches
most*. They connect through

$$ J^{\!\top}J=V\Sigma^2 V^{\!\top}, $$

so the right-singular vectors $v_i$ are eigenvectors of $J^{\!\top}J$ with
eigenvalues $\lambda_i=\sigma_i^2$. But call them **singular directions**, not PCA
components — you are studying the transformation $J$, not a data distribution.

## 9.7 Label noise vs tangent noise: why iMF's reversal helps

Standard flow matching puts the noise only in the *label*:

$$ L=\|v_\theta-v_c\|^2,\qquad v_c=v+\eta, $$

and MSE averages it out: $\mathbb E[v_c\mid z]=v$. Original MeanFlow instead feeds
the *same* noisy sample into a learned JVP, turning it into $J_z u_\theta\,\eta$,
which the Jacobian can distort (§9.4–9.5). The structural distinction:

$$ \text{ordinary regression: } v_c \text{ is only a label} \quad\text{vs}\quad \text{original MF: } v_c \text{ is also an input to a learned JVP}. $$

**Intermediate fix (useful but incomplete).** Replace the noisy tangent with a
model estimate of the marginal field, $v_\theta(z,t)=u_\theta(z,t,t)$ (the diagonal
limit $r\to t$, §6.17), giving
$u_{\rm tgt}=v_c-\Delta[J_z u_\theta\,v_\theta+\partial_t u_\theta]$. This removes
the noisy $v_c$ from the tangent — a real improvement — but $u_{\rm tgt}$ still
contains $\dot u_\theta$, so the target still moves (§9.1).

**iMF's reversal.** Use the *other* arrangement of the identity, $v=u+\Delta\dot u$,
and treat the whole left side as the prediction:

$$ V_\theta=u_\theta+\Delta\,\dot u_\theta,\qquad L_{\rm iMF}=\mathbb E\|V_\theta-v_c\|^2. $$

Now the regression target is the *fixed, data-derived* label $v_c$; the population
optimum is $V_\theta=\mathbb E[v_c\mid z,t]=v$. The predictor still moves (you are
training it) but the thing it aims at is nailed down by the path construction —
a cleaner statistical problem, while $u_\theta$ remains the underlying
one-step-capable parameterization.

## 9.8 CFG inside original MeanFlow

How does original MeanFlow bake guidance into a one-step model? Take a labeled
example $(x,c)$, sample $\epsilon,t,r$, form $z_t=(1-t)x+t\epsilon$, and take the
raw sampled velocity $v_{\rm sample}=\epsilon-x$. Estimate the *unconditional*
instantaneous velocity from the network on the diagonal with the class dropped,

$$ v_u^\theta=u_\theta(z_t,t,t,\varnothing), $$

then build the guided sample

$$ v_g=v_u^\theta+\omega\,(v_{\rm sample}-v_u^\theta). $$

Because $\mathbb E[v_{\rm sample}\mid z_t,c]=v_{\rm cond}$, its conditional mean is
$v_u+\omega(v_{\rm cond}-v_u)$ — exactly CFG. So $v_g$ is a stochastic sample of the
desired guided instantaneous field, and MeanFlow learns the average of that field.

## 9.9 Two independent axes: conditional/unconditional vs $r=t$ / $r<t$

A subtlety that is easy to garble: class dropout and the diagonal query are
**different** axes. For a subset of examples the class is dropped; those use the
raw $v_{\rm sample}$ as the target (unconditional, *no* CFG), while conditional
examples use $v_g$. Separately, the diagonal evaluation $u_\theta(z_t,t,t,\varnothing)$
with $r=t$ is only an *auxiliary* query to estimate instantaneous unconditional
velocity — it is **not** "the guided case." The main prediction is still
$u_\theta(z_t,r,t,y)$ with $r\le t$. Keep the axes separate:

$$ \underbrace{\text{conditional vs unconditional}}_{\text{is }c\text{ dropped?}} \qquad\text{and}\qquad \underbrace{r=t \text{ vs } r<t}_{\text{diagonal query vs interval}}. $$

## 9.10 Why original MF bakes in the CFG scale

In multistep diffusion you pick $\omega$ at each inference step and recompute
$v_{\rm CFG}^{(\omega)}$ on the fly. MeanFlow cannot: it learns a one-step
*average* $u^{(\omega)}$, and changing $\omega$ changes the guided field
$v^{(\omega)}$, which changes the trajectory $z^{(\omega)}$, which changes the
entire integral. Hence

$$ u^{(2)}\neq u^{(5)} \quad\text{in general}, $$

so original MeanFlow effectively bakes the single training-time $\omega_0$ into the
learned conditional mean flow — a loss of test-time flexibility that iMF targets.

## 9.11 iMF makes $\omega$ an input: embedding and in-context conditioning

iMF learns the whole *family* $\omega\mapsto u^{(\omega)}$ by conditioning the
network on the guidance strength,

$$ u_\theta(z,r,t,c,\omega,\dots),\qquad \omega\sim p(\omega)\ \text{during training}, $$

so the same image/class recurs with different requested $\omega$, and inference
picks $\omega\in\{2,4,8,\dots\}$ with no retraining. Since $\omega$ is a scalar but
the transformer works in $\mathbb R^{d_{\rm model}}$, it is embedded like a
timestep: $\omega\to e_\omega$ via Fourier/sinusoidal features $\to$ MLP. iMF feeds
these through **in-context conditioning** — conditions become tokens concatenated
with the latent tokens rather than only driving AdaLN-style scale/shift:

$$ [\,e_c,\,e_t,\,e_r,\,e_\omega,\,e_{t_{\min}},\,e_{t_{\max}},\,z_1,\dots,z_N\,], $$

so image tokens attend directly to condition tokens. The authors report this
handles many heterogeneous conditions while reducing model size.

## 9.12 The guidance interval $[t_{\min},t_{\max}]$ and 1-NFE

The deepest subtlety: why pass a *time interval* to a *one-step* model? Because
$u$ is defined as the average of an underlying continuous field, and you can make
CFG active on only part of that virtual trajectory:

$$ v_{\rm guided}(z_t,t)= \begin{cases} v_{\rm CFG}(z_t,t), & t\in[t_{\min},t_{\max}],\\[2pt] v_{\rm base}(z_t,t), & \text{otherwise}, \end{cases} \qquad u^{(\omega,t_{\min},t_{\max})}=\frac1{t-r}\int_r^t v_{\rm guided}(z_\tau,\tau)\,d\tau. $$

The one-step network learns the *total displacement* that this virtual schedule
would produce — it never traverses those times at inference. This is the entire
MeanFlow philosophy: **learn the result of integrating a trajectory instead of
integrating it**. The analogy: "drive Boston→New York, using the highway only
between mile 50 and 150" can be answered by a map that predicts the final
displacement directly, without simulating every mile. Released iMF checkpoints are
evaluated at **1 NFE** with, e.g., $\omega=8$, $t_{\min}=0.4$, $t_{\max}=0.65$.

## 9.13 Guidance interval vs number of inference steps

These are orthogonal variables and must not be conflated:

$$ [t_{\min},t_{\max}]=\text{where guidance is conceptually active on the underlying flow}, $$
$$ \mathrm{NFE}=\text{how many network evaluations you actually run to generate}. $$

So $t_{\min}=0.4,\ t_{\max}=0.65$ with $\mathrm{NFE}=1$ is perfectly consistent —
and is exactly how iMF is evaluated.

## 9.14 The full FM → MF → modified MF → iMF ladder

$$ \textbf{FM:}\quad v_\theta(z,t)\to v_c,\qquad v_\theta^\ast=v,\qquad \text{integrate } \tfrac{dz}{dt}=v_\theta \text{ (multistep)}. $$
$$ \textbf{MF:}\quad u_{\rm tgt}=v_c-\Delta\,\mathrm{JVP}(u_\theta;v_c),\qquad u_\theta\to\operatorname{sg}(u_{\rm tgt}). $$
Enables one-step $z_0=z_1-u(z_1,0,1)$; but noisy $v_c$ enters the JVP, the target
moves, and $\omega$ is fixed at train time.
$$ \textbf{Modified MF:}\quad u_{\rm tgt}=v_c-\Delta\,\mathrm{JVP}(u_\theta;v_\theta),\quad v_\theta=u_\theta(z,t,t). $$
Removes the noisy tangent, but the target still moves.
$$ \textbf{iMF:}\quad V_\theta=u_\theta+\Delta\,\mathrm{JVP}(u_\theta;v_\theta)\to v_c,\qquad V_\theta^\ast=v. $$
Core target is FM's fixed data label, yet $u_\theta$ stays the one-step
parameterization — and $(\omega,t_{\min},t_{\max})$ are inputs. The one-sentence
compression:

$$ \textbf{FM: learn the local arrow } v;\quad \textbf{MF: learn the average arrow } u;\quad \textbf{iMF: still learn } u \text{, but through a cleaner } v\text{-regression}. $$

> **Key takeaway.** Stop-gradient only freezes MeanFlow's target *within* an
> update — across updates the target $v_c-\Delta\dot u_{\theta_k}$ still drifts, so
> original MF is bootstrapped regression toward a moving target. The second,
> independent flaw is that the *noisy* conditional label $v_c=v+\eta$ enters the
> JVP as a tangent, where the Jacobian's singular directions (SVD
> $J=U\Sigma V^\top$, variance scaled by $\sigma_i^2$) can amplify it — harmless as
> a label, harmful as a tangent. iMF fixes both by reversing the identity to
> $V_\theta=u_\theta+\Delta\dot u_\theta\to v_c$ (fixed data label, optimum $v$)
> while keeping $u_\theta$ one-step-capable, and by making guidance
> $(\omega,t_{\min},t_{\max})$ *inputs* via in-context condition tokens. A one-step
> model can still honor a guidance *interval* because it learns the integral of a
> virtual guided flow — $t_{\min}{=}0.4,t_{\max}{=}0.65$ at $\mathrm{NFE}{=}1$ is
> not a contradiction.

---

# Chapter 10: Conditioning plumbing — LayerNorm affine, adaLN(-Zero), Fourier features, and how iMF tokenizes every condition

Chapter 9 (§9.11) said iMF "turns conditions into tokens" and embeds $\omega$ "like
a timestep." That sentence hides three separate pieces of machinery that are worth
pulling apart and getting exactly right, because they recur everywhere in diffusion
backbones: (1) *normalization* — what LayerNorm computes and what "no-affine" means;
(2) *modulation* — how a condition becomes a scale/shift (adaLN) or a gate
(adaLN-Zero); and (3) *scalar-to-vector/token* maps — Fourier features + MLPs, and
how iMF replicates each embedding into several typed tokens. The cleanest mental
model keeps these three axes separate. This chapter builds each from the definition,
then uses them to state precisely what original MeanFlow did, what the released iMF
changed, and why the two "zeros" people mention are *not* the same thing.

## 10.1 Plain LayerNorm, and what "no-affine" actually means

Chapter 2 (§2.2) said LayerNorm "normalizes each token across its hidden
dimensions." Make that concrete. For one token $h\in\mathbb R^d$ LayerNorm first
computes the per-token mean and variance across the $d$ feature coordinates,

$$ \mu=\frac1d\sum_{i=1}^d h_i,\qquad \sigma^2=\frac1d\sum_{i=1}^d (h_i-\mu)^2, $$

and standardizes:

$$ \hat h=\frac{h-\mu}{\sqrt{\sigma^2+\epsilon}}. $$

*Ordinary* LayerNorm does not stop there — it then applies a **learned per-channel
affine** with parameters $a,b\in\mathbb R^d$ (PyTorch calls this `elementwise_affine`):

$$ \operatorname{LN}(h)=a\odot\hat h+b. $$

"$\operatorname{LN}_{\text{no-affine}}$" means: **do the standardization, and skip
that learned affine.** You stop at

$$ \boxed{\ \hat h=\frac{h-\mu}{\sqrt{\sigma^2+\epsilon}}\ } $$

with no fixed $a,b$ at all. In PyTorch this is `nn.LayerNorm(d,
elementwise_affine=False)`. The point of deleting $a,b$ is not that the affine is
useless — it is that we are about to let *the condition* provide it instead. So the
right framing is **not** "fixed LayerNorm affine *plus* adaptive affine"; it is
"normalization only, and the condition supplies the one affine transform."

## 10.2 adaLN: the condition supplies the affine

Adaptive LayerNorm (adaLN) takes the standardized $\hat h$ and applies an affine
whose scale and shift are **functions of the conditioning vector** $c$:

$$ \boxed{\ \operatorname{AdaLN}(h,c)=\bigl(1+\gamma(c)\bigr)\odot\hat h+\beta(c)\ } $$

where $\gamma(c),\beta(c)\in\mathbb R^d$ are produced by a small network from $c$
(§10.5). Two details that matter:

- The "$1+\gamma$" **centers the scale at the identity**: when the network outputs
  $\gamma(c)=0,\ \beta(c)=0$, adaLN reduces to plain standardization. Predicting a
  multiplier *around* $1$ (rather than around $0$) is far better conditioned.
- $\gamma(c),\beta(c)$ are one vector *per sample*, broadcast across all $N$ tokens.
  So adaLN modulates **the whole image the same way** — exactly why it is the right
  home for *global* conditions (time, class, a pooled style vector) and the wrong
  home for anything that must differ per spatial position.

## 10.3 adaLN-Zero: a condition-gated residual, initialized to zero

adaLN-Zero (the DiT block) adds a third condition-dependent quantity: a **gate**
$g(c)\in\mathbb R^d$ multiplying the *entire residual branch*, not just the
normalized input. For one sub-layer $F$ (attention or MLP):

$$ \boxed{\ h' = h + g(c)\odot F\!\Bigl(\,(1+\gamma(c))\odot\operatorname{LN}_{\text{no-affine}}(h)+\beta(c)\,\Bigr)\ } $$

so one block consumes **six** condition-derived vectors: $(\gamma,\beta,g)$ for the
attention branch and $(\gamma,\beta,g)$ for the MLP branch — the `chunk(6)` seen in
every DiT implementation.

The "**Zero**" is a specific initialization: the last layer of the network that
produces $(\gamma,\beta,g)$ is initialized to **zero weights and zero bias**, so at
step 0 the module outputs $g(c)=0$ for every $c$, and therefore

$$ h' = h + 0\cdot F(\dots) = h. $$

Every block is the identity at initialization. The whole stack passes $x_t$ through
untouched — no variance blow-up from dozens of randomly-initialized blocks
compounding — and each block "switches itself on" only as its gradient says it has
something to contribute. This is why the DiT ablation ranks
$\text{in-context} < \text{cross-attn} < \text{adaLN} < \text{adaLN-Zero}$, the last
by a wide margin.

## 10.4 Two different "zeros": adaLN-Zero conditioning vs zero-initialized residual branches

This distinction is the one people most often garble, and iMF forces the issue.
There are two independent ideas that both involve a zero:

| Idea | What is zeroed | Purpose |
|---|---|---|
| **adaLN-Zero *conditioning*** | the MLP that maps $c\mapsto(\gamma,\beta,g)$ | route the condition as a gated scale/shift, starting as identity |
| **Zero-initialized residual branch** | a learnable per-channel scale $\gamma_{\text{res}}$ at the *end* of $F$, with **no condition involved** | make each residual block $x+F(x)\approx x$ at init |

The second is just: give the last operation of a residual branch a per-channel scale
$\gamma_{\text{res}}$ initialized to $0$, so initially $F(x)\approx 0$ and
$x+F(x)\approx x$. It is a pure signal-propagation trick; it says nothing about how
the condition enters. You can keep this residual trick while throwing away
adaLN-Zero conditioning entirely — which is **exactly** what iMF does (§10.11).

## 10.5 What an MLP is, and why two linear layers and not one

The $\gamma(c),\beta(c),g(c)$ above, and every scalar→vector map below, are produced
by an **MLP** — here meaning the standard two-layer block:

$$ \boxed{\ \operatorname{MLP}(x)=W_2\,\sigma(W_1 x+b_1)+b_2\ },\qquad \sigma=\text{SiLU or GELU}. $$

Why two linear layers with a nonlinearity between, rather than one? A single linear
map can only produce

$$ Wx+b, $$

an affine function — it cannot represent any nonlinear relationship among features.
Composing two linear maps with nothing between them is *still* linear
($W_2W_1x+\dots$), so it buys nothing. Inserting a pointwise nonlinearity $\sigma$ in
the middle is what lets the block approximate genuinely nonlinear maps such as
$t\mapsto\gamma(t)$, $t\mapsto\beta(t)$, or $(t,r,\omega)\mapsto$ a useful
representation. That middle nonlinearity is the entire reason the layer exists.

## 10.6 Fourier features: why sin/cos of a scalar lets an MLP learn complicated functions

A raw scalar $t$ fed to a linear layer contributes only a rank-1 update — the layer
can barely do anything nonlinear with it, and MLPs are empirically poor at learning
high-frequency functions of a low-dimensional input. The fix is to first expand $t$
into a **sinusoidal / Fourier feature** vector:

$$ \boxed{\ \phi(t)=\bigl[\sin(\omega_1 t),\cos(\omega_1 t),\dots,\sin(\omega_k t),\cos(\omega_k t)\bigr]\ } $$

with a geometric ladder of frequencies $\omega_i$, then pass $\phi(t)$ through an MLP:
$\ \phi(t)\to\operatorname{MLP}\to e_t$. This is **Fourier features / a sinusoidal
embedding**, not a literal Fourier *transform*: we are not solving for coefficients,
we are handing the network a rich nonlinear basis and letting it learn which
combinations matter.

Why a basis of sinusoids helps is the classical-analysis fact that a wide class of
functions can be approximated by combinations of sinusoids,

$$ f(t)\approx a_0+\sum_k\bigl[a_k\cos(\omega_k t)+b_k\sin(\omega_k t)\bigr], $$

so exposing $\{\sin(\omega_k t),\cos(\omega_k t)\}$ and letting an MLP form arbitrary
combinations makes complicated dependence on $t$ easy to represent. The frequencies
span scales:

$$ \omega_i\ \text{small}\ \Rightarrow\ \text{slow variation (coarse "early vs late")},\qquad \omega_i\ \text{large}\ \Rightarrow\ \text{fast variation (distinguish }t{=}0.500\text{ from }0.505). $$

Compactly: **Fourier features expose many time scales; the MLP learns which
combinations the task needs.**

## 10.7 Fourier-time frequency vs RoPE positional frequency — same tool, different variable

A recurring confusion: both the timestep embedding and RoPE use $\sin/\cos$ with a
frequency ladder, so it is tempting to think "frequency" means the same thing in
both. It does not — the *variable being encoded* is different.

- **Fourier time embedding:** frequency means **oscillation as the scalar $t$
  changes**. $\sin(t)$ varies slowly in $t$; $\sin(100t)$ varies rapidly. Low/high
  frequency $=$ slow/fast variation of the condition value. This has nothing to do
  with which tokens are near or far.
- **RoPE:** the same $\sin/\cos$ frequencies **rotate query/key coordinates as token
  *position* changes**, so the dot product $q_m\cdot k_n$ depends only on the
  *relative* offset $m-n$. Here frequency relates to **positional relationships
  between tokens**.

$$ \boxed{\ \text{Fourier time: frequency} = \text{variation vs the scalar } t;\qquad \text{RoPE: frequency} = \text{variation vs token position.}\ } $$

Same mathematical tool ($\sin/\cos$), different argument. Near/far *token* structure
is RoPE's business; it is not what a timestep embedding encodes.

## 10.8 What original MeanFlow actually did: adaLN-Zero on a summed condition vector

With the plumbing defined, state the architectures precisely. Original MeanFlow used
the **DiT-style backbone with adaLN-Zero conditioning**. Each condition is embedded,

$$ r\to e_r,\qquad t\to e_t,\qquad c\to e_c, $$

and the embeddings are **summed into a single conditioning vector**,

$$ \boxed{\ e_{\text{cond}}=e_r+e_t+e_c\ }, $$

which then drives the per-block $(\gamma,\beta,g)$ of adaLN-Zero (§10.3). The
conditions never enter through cross-attention or as tokens — they only modulate
scale/shift/gate.

The iMF authors' objection is a *capacity/overburden* argument: once you add many
heterogeneous conditions —

$$ r,\ t,\ c,\ \omega,\ t_{\min},\ t_{\max}, $$

— collapsing all of them into one summed vector and asking a per-block adaLN-Zero MLP
to disentangle them becomes a bottleneck.

## 10.9 What iMF does instead: tokenize every condition (8 class tokens, 4 per scalar)

iMF turns each condition into **its own set of tokens** and concatenates them with
the $N$ image-latent tokens along the sequence dimension, so image tokens attend to
condition tokens through ordinary self-attention (this is the "in-context
conditioning" of §9.11 — here is the part §9.11 omitted: the counts and the typing).
The released configuration is

$$ \boxed{\ 8\ \text{class tokens}\ },\qquad \boxed{\ 4\ \text{tokens per other (scalar) condition type}\ }, $$

i.e. the sequence fed to the transformer is schematically

$$ \bigl[\underbrace{\text{class}}_{8},\ \underbrace{r}_{4},\ \underbrace{t}_{4},\ \underbrace{\omega}_{4},\ \underbrace{t_{\min}}_{4},\ \underbrace{t_{\max}}_{4},\ \underbrace{z_1,\dots,z_N}_{\text{image}}\bigr]. $$

Why $8$ for class and $4$ for each scalar? It is an **empirical** choice, not a
theorem: the authors report that using multiple tokens per condition is what closes
the gap that plain (single-token) in-context conditioning had against adaLN-Zero, and
that this multi-token scheme both improved FID in their ablation *and* reduced model
size. Whether you picture the condition tokens "at the front" or "interleaved" is
secondary; the content is that they all live in one self-attention sequence.

## 10.10 How each iMF scalar becomes tokens: sin/cos → 2-layer MLP → replicate → type embedding

For the **continuous** conditions $r,t,\omega,t_{\min},t_{\max}$, iMF uses a standard
positional (sinusoidal) embedding followed by a **two-layer MLP** — exactly the
$\phi(\cdot)\to\operatorname{MLP}$ pipeline of §10.5–10.6:

$$ t\xrightarrow{\phi}\phi(t)\xrightarrow{\operatorname{MLP}_t} e_t,\qquad \omega\xrightarrow{\phi}\phi(\omega)\xrightarrow{\operatorname{MLP}_\omega} e_\omega,\qquad\text{(same for } r,t_{\min},t_{\max}). $$

Each resulting embedding is then **replicated into that condition's token slots**
(e.g. $e_t\to[e_t^{(1)},\dots,e_t^{(4)}]$), and a **learned type embedding** is added
so the transformer knows *which kind* of condition each token is:

$$ \boxed{\ \text{scalar}\ \xrightarrow{\sin/\cos}\ \xrightarrow{\text{2-layer MLP}}\ \xrightarrow{\text{replicate into slots}}\ +\ \text{learned type embedding}\ } $$

The slots are therefore not literally identical copies at the final representation —
the type embedding (and the attention that follows) differentiates them. The
**discrete** condition, the class $c$, needs no sinusoids: it maps through a learned
class embedding directly, and is given $8$ slots instead of $4$.

## 10.11 iMF removes adaLN-Zero conditioning but keeps zero-initialized residuals

The sharp architectural statement, and the payoff of §10.4: iMF

$$ \boxed{\ \text{completely removes adaLN-Zero as the conditioning mechanism}\ } $$

— conditions no longer generate $(\gamma(c),\beta(c),g(c))$ per block; they enter only
as tokens (§10.9). The transformer still has normalization, attention, MLPs, and
residual connections; what is gone is the condition-driven per-block scale/shift/gate.

**But** iMF *retains* the second, condition-free zero trick (§10.4): the last
operation of each residual branch carries a learnable per-channel scale
$\gamma_{\text{res}}$ initialized to $0$, so that at init

$$ F(x)\approx 0\ \Rightarrow\ x+F(x)\approx x, $$

preserving the identity-at-init property that made training stable in the first
place. So the correct one-liner is: **iMF drops adaLN-Zero *conditioning* but keeps
zero-initialized *residual branches*.** The two zeros are independent, and iMF keeps
exactly one of them.

## 10.12 The iMF auxiliary velocity head: shared trunk, last 8 layers unshared, JVP-only

Earlier (Ch. 6–9) we approximated the tangent $v_\theta$ needed inside the JVP by the
diagonal query $v_\theta(z_t,t)=u_\theta(z_t,t,t)$. The released iMF is more
sophisticated: it uses a **separate auxiliary head** $v_\theta$ that **shares most of
the network** with the main $u_\theta$, with only the **last $L=8$ layers unshared**.
That head is trained with a direct Flow-Matching auxiliary loss against the fixed
data label,

$$ \boxed{\ \mathcal L_{\text{aux}}=\bigl\|\,v_\theta-(\epsilon-x)\,\bigr\|^2\ }, $$

and its output is used **only as the velocity (tangent) input to the JVP** — it is
*not* used at inference. Inference still runs the one-step $u_\theta$ map. So the
practical picture is: one shared trunk, two small heads — $u_\theta$ (the one-step
generator, used at sampling) and $v_\theta$ (an instantaneous-velocity estimator,
used only to supply a clean tangent during training), the latter regressed on the
same fixed label $\epsilon-x$ that makes iMF's reversed identity well-behaved (§9.14).

> **Key takeaway.** Keep three axes separate. **Normalization** is
> $\hat h=(h-\mu)/\sqrt{\sigma^2+\epsilon}$; "no-affine" just drops LayerNorm's own
> learned $a,b$ so the condition can supply them. **Modulation** is how a condition
> enters: adaLN gives a per-sample scale/shift $(1+\gamma(c))\hat h+\beta(c)$,
> adaLN-Zero adds a zero-initialized gate $g(c)$ so every block starts as the
> identity. **Scalar→token** is Fourier features ($\sin/\cos$ of the *scalar*, whose
> frequency means slow/fast variation in that scalar — not RoPE's token-distance)
> followed by a 2-layer MLP, which needs its middle nonlinearity to be more than
> affine. Original MeanFlow summed $e_r+e_t+e_c$ and drove adaLN-Zero; iMF instead
> **removes adaLN-Zero conditioning entirely** and feeds every condition as tokens
> (8 for class, 4 per scalar, each sinusoid→MLP→replicated→typed) into
> self-attention, while **keeping** the condition-free zero-initialized residual
> branches, and adds a mostly-shared auxiliary $v_\theta$ head (last 8 layers
> unshared, FM loss $\|v_\theta-(\epsilon-x)\|^2$) used only to supply the JVP tangent
> at training time, never at inference.


---
---

# Part II — World Models

*Everything about learned world models lives in this Part. It is split into three
sections:*

- **Section II.A — Video world models & consistency evaluation.** How to measure
  whether a generated, camera-controlled world stays consistent: global semantic
  similarity, same-view revisits, and MEt3R (Chapter 11); then how WorldPlay,
  WorldCrafter and World-T³ implement memory and how they compare (Chapter 12).
- **Section II.B — JEPA & latent world models.** The non-generative branch:
  predict *features*, not pixels. I-JEPA → V-JEPA → V-JEPA 2/2-AC → V-JEPA 2.1,
  then the planning models DINO-WM, JEPA-WMs, LeJEPA and LeWorldModel (Chapter 13).
- **Section II.C — Geometry for world models.** Camera models, epipolar geometry,
  scale ambiguity, DUSt3R/VGGT/VGGT-Ω reconstruction, the normalization family,
  and how camera geometry is encoded and injected into video world models
  (Chapter 14).

Related material outside this notebook: `world-models/world-models-course.html`
(the end-to-end course; Lesson 11 covers V-JEPA 2), and the paper PDFs in
`world-models/papers/` (`jepa/` for the JEPA family, `video-world-models/` for
interactive video generators like WorldPlay, World-T3, WorldCrafter and BiWM).

---
---

# Section II.A — Video world models & consistency evaluation

*Generative (pixel-rendering) world models and how to evaluate them.*

---
---

# Chapter 11: Evaluating world-model consistency — semantic similarity, revisits, and MEt3R

A camera-controlled world model generates frames as the camera moves. Ask "is it
consistent?" and you are really asking several different questions. Did it remember
what was in the room? Do two overlapping views describe *one* 3D scene? Did it
follow the camera commands? Do the frames look good? This chapter separates those
questions. It shows exactly what a "semantic similarity" score compares, why it
is blind to geometry, and how **MEt3R** aligns two views geometrically before it
compares their features.

## 11.1 Global semantic similarity: exactly what is compared

Take two generated frames $I_A, I_B$. Pass each through the **same** pretrained
image encoder $E$ (CLIP, DINO, …):

$$ z_A = E(I_A),\qquad z_B = E(I_B),\qquad z_A,z_B\in\mathbb R^D . $$

These are learned descriptions of the images, not flattened RGB pixels. The score
is their cosine similarity:

$$ \boxed{\ S_{\text{global}}(I_A,I_B)=\frac{z_A^\top z_B}{\|z_A\|\,\|z_B\|}\ } $$

For unit-normalized vectors it is just the dot product $z_A^\top z_B$.

"Semantic similarity" is **not one standardized metric**. You must state the encoder
and how its features are pooled into a single vector (CLS token, mean-pooling, …).
Changing either one changes the number.

**Why it is blind to geometry — worked example.**

- Frame A: a living room with a blue sofa beside a table.
- Frame B: a similar living room, but the table has moved and the sofa has changed
  shape.

Both embeddings say "living room, sofa, table", so $S_{\text{global}}$ can stay high.

> A high global similarity does **not** establish that the same objects occupy
> consistent 3D locations. It catches large content changes; it cannot measure
> geometric consistency.

## 11.2 Two different tests: revisit fidelity vs multiview consistency

| Evaluation | Which two frames? | Must camera views match? | Question answered |
|---|---|---|---|
| **Revisit fidelity** | An earlier frame and a later return to that view | Ideally yes | Did the model *remember* what was there? |
| **Multiview consistency** | Two overlapping views of the scene | No | Could these be observations of *one* consistent scene? |

**Same-view revisit (controlled).**

1. Start at pose $C_0$ and generate $I_0$.
2. Move around the room.
3. Return to the requested pose $C_0$ and generate $I_{\text{return}}$.
4. Compare $I_0$ with $I_{\text{return}}$.

For a static scene, with matching position, orientation, intrinsics and crop, the two
should agree closely. If they disagree, there are **two possible causes**:

- the model changed the room (a memory failure);
- the model did not follow the requested pose (a camera-control failure).

So **camera-following accuracy and scene-memory accuracy must be measured
separately**. In an *uncontrolled* video, time alone does not tell you the camera
returned. Place recognition plus geometric verification can propose revisits, but
those proposals are estimates.

**Different-view consistency.** Take a sofa seen from the doorway ($I_A$) and the
same sofa seen from one metre to the right ($I_B$). The sofa *should* occupy
different pixels, so comparing pixels directly would penalize a legitimate change
of viewpoint. You must align the views geometrically first. That is what MEt3R
does. MEt3R does **not** pick the frame pairs for you: you choose them, and it
scores them. Its original experiments mostly scored *consecutive* frame pairs and
never required a return to the initial view.

## 11.3 MEt3R step by step

Running example: $I_A$ = frame 20, $I_B$ = frame 21 of a generated video. They are
overlapping views of one room, and both are generated. **No real reference photo
is needed** for the pairwise score.

**Step 1 — a 3D point for every pixel (DUSt3R).** DUSt3R takes the *pair* and
predicts two point maps

$$ X_A, X_B\in\mathbb R^{H\times W\times 3},\qquad X_A[u,v]=(X,Y,Z). $$

$X_A[u,v]=(X,Y,Z)$ means "the surface visible at pixel $(u,v)$ of A is estimated
to be at this 3D location". Both maps share **one coordinate frame**, tied to the
first camera. They are not two point clouds with independent origins. Suppose a
table corner sits at pixel $(100,80)$ in A and $(70,85)$ in B. If reconstruction
succeeds, both pixels get approximately the same 3D point. These are predictions,
not ground truth.

**Step 2 — a feature at every location (DINO + FeatUp).** DINO gives spatial
features and FeatUp upsamples them to a dense grid:

$$ F_A,F_B\in\mathbb R^{H\times W\times D}. $$

| Quantity | Meaning |
|---|---|
| $X_A[u,v]\in\mathbb R^3$ | *where* the visible surface is estimated to be |
| $F_A[u,v]\in\mathbb R^D$ | a learned description of *what* is there |

Geometry says **where** to compare; features say **what** to compare.

**Step 3 — attach features to points.** Form the pairs $\big(X_A[u,v],F_A[u,v]\big)$.
The result is a point cloud whose points carry feature vectors instead of RGB.
Build one cloud for A and one for B, and **do not merge them**: the score needs
both observations kept separate.

**Step 4 — render both clouds into one view.** Project A's cloud and B's cloud with
the *same* camera projection. This gives two feature images with identical viewing
geometry:

$$ \widehat F_A,\qquad \widehat F_{B\to A}. $$

The table corner observed in A and the corner observed in B should now land on
(approximately) the same pixel, where their features can be compared. This
unproject-and-render step is the core of MEt3R. Note that it is **not** a single
floor homography for the whole room. Each pixel has its own depth, so the
alignment accounts for parallax.

**Step 5 — compare only where both views have coverage.** Some surfaces are visible
in only one view. Let $j$ index pixels of the comparison image, and define the
overlap mask

$$ M_j=\begin{cases}1,&\text{both rendered feature maps contain information at } j,\\0,&\text{otherwise.}\end{cases} $$

Average the local cosine similarity over the overlap:

$$ S(A,B)=\frac{\displaystyle\sum_j M_j\,\frac{\widehat F_A(j)^\top \widehat F_{B\to A}(j)}{\|\widehat F_A(j)\|\,\|\widehat F_{B\to A}(j)\|}}{\displaystyle\sum_j M_j}. $$

The mask marks where both renderings have coverage. It is **not** an oracle that
guarantees the correspondences are correct. Repeat with B as the reference view
and symmetrize:

$$ \boxed{\ \mathrm{MEt3R}(A,B)=1-\frac{S(A,B)+S(B,A)}{2}\ } $$

Lower is better. Since each cosine lies in $[-1,1]$, the theoretical range is $[0,2]$.

**Worked example (illustrative numbers only).** Suppose $S(A,B)=0.92$ and
$S(B,A)=0.96$:

$$ \mathrm{MEt3R}=1-\frac{0.92+0.96}{2}=1-0.94=0.06 . $$

**What "no camera poses required" means.** You do not have to supply externally
measured poses. The method still needs geometry and a projection in order to
render. It gets both from the reconstruction: projection parameters are estimated
from the predicted point maps.

## 11.4 Why DUSt3R and not VGGT? (and how to test a swap)

There is no fundamental rule that requires DUSt3R. Part of the reason is
historical: MEt3R appeared in January 2025 and VGGT in March 2025.

| Component | What it supplies |
|---|---|
| DUSt3R (inside MEt3R) | geometry for an image **pair** |
| VGGT | joint camera parameters, depth, point maps and tracks for image **collections** |
| MEt3R | a consistency **score** built from geometry + visual features |

VGGT's richer outputs make it a plausible replacement. However, **a stronger
reconstructor does not automatically give a stronger metric**:

1. The reconstruction decides *which locations* get compared.
2. Swapping the reconstructor changes the alignment, the overlap and the failure
   modes.
3. A strong reconstructor might *impose* a plausible single-scene interpretation on
   images that are actually inconsistent, which would hide the very errors you
   want to detect.
4. So you have to *test* whether the modified score detects controlled
   inconsistencies better and agrees better with human judgments.

**Experiment design.** Inject known edits (move an object, remove it, change its
shape). Then compare DUSt3R-based and VGGT-based scoring under matched conditions.
Call the result a **modified metric**: its numbers are not directly comparable to
published MEt3R scores.

## 11.5 Evidence, blind spots, and the four-measurement protocol

The original evaluation used 100 RealEstate10K test sequences. One revealing
comparison:

| Generator | MEt3R $\downarrow$ | FID $\downarrow$ |
|---|---|---|
| DFM | 0.026 | 73.02 |
| MV-LDM | 0.036 | 37.29 |

DFM is *more consistent* by MEt3R, while MV-LDM has *better image quality* by FID.
Consistency and visual quality are **measurably different properties**. The
ablations also examined the feature choice, RGB-based comparison, and the overlap
mask. Removing the overlap normalization degraded the metric.

For world-model research, keep **four separate measurements**:

| Property | Test |
|---|---|
| Local multiview consistency | Score overlapping views after geometric alignment (MEt3R-style) |
| Long-term memory | Return to earlier views after substantial exploration |
| Camera following | Compare requested motion with estimated/generated motion |
| Visual quality | Artifacts, sharpness, realism (FID-style) |

Why all four? Each one alone can be gamed:

- A **frozen video** is perfectly consistent and ignores the camera commands.
- Two images can **agree with each other** while showing the wrong room.
- Adjacent frames can change only slightly while the scene **drifts** a long way
  over a long rollout.

> **Key takeaway.** Global semantic similarity is a cosine between two pooled
> embeddings: good for catching content changes, blind to 3D layout. MEt3R first
> reconstructs a shared 3D frame (DUSt3R point maps), attaches dense DINO/FeatUp
> features to the points, renders both views' feature clouds into one projection,
> and averages the masked local cosine, giving
> $1-\tfrac{S(A,B)+S(B,A)}{2}$ with lower being better. It scores pairs you
> choose. It needs no external poses but still depends on the reconstructor.
> Swapping in VGGT creates a *new* metric that must be re-validated. Measure
> consistency, memory, camera-following and quality separately.

---
---

# Chapter 12: Memory in streaming video world models — WorldPlay, WorldCrafter, World-T³

A streaming world model generates video one chunk at a time while you steer the
camera. Its attention can only see a few seconds of context. So the moment you
turn around, the room behind you has to be **remembered**, not re-imagined. This
chapter takes apart the three memory designs studied for the Gabriele reading set.
Each answers "how does the model recall a place it saw a minute ago?" differently:

- **WorldPlay** (Tencent Hunyuan, ICML 2026): *retrieve* raw old frames, renumber their positions.
- **WorldCrafter** (Tencent ARC + PKU, 2026): *re-render* old frames from the upcoming camera with a 3-D-aware network.
- **World-T³** (incl. Brown, 2026): *write* the past into a fixed-size matrix by test-time least squares.

It then covers the practical questions: how long each memory lasts, how many GB it
costs, how the ORBIA benchmark scores them, whether their numbers are comparable,
which sampler they use and what "no CFG" means, and how several models share a GPU.
Sections 12.11–12.19 then go one level deeper: camera geometry with every vector's
coordinate frame named, the four camera encodings (raw, Plücker, PRoPE, UCPE) and
CamAdaLN, which frame each model uses for each step, the inside of one DiT block,
the full training recipes, and DMD / Self-Forcing / Context Forcing distillation.
Facts about WorldPlay and WorldCrafter were checked line by line against their
released repos (`world-models/repos/HY-WorldPlay`, `world-models/repos/WorldCrafter`).
World-T³ has no code, so its facts come from the paper.

## 12.1 Units and the core problem

Video models never see pixels directly. A causal 3-D VAE compresses **4 video frames
into 1 latent frame**, and the transformer works on patches ("tokens") of those
latents.

| | WorldPlay | WorldCrafter | World-T³ |
|---|---|---|---|
| Chunk generated per step | 4 latents = 16 frames | 9 latents = 33 frames | 3 latents = 12 frames |
| Latent grid | $30\times52$ (480p), 32 ch | $48\times80$, 16 ch | $44\times80$, 48 ch |
| Tokens per latent | 1,560 | 960 (patch $1{\times}2{\times}2$) | 880 |

Attending to every past token is impossible: cost grows quadratically. So every
model keeps a **bounded context** (what attention sees exactly) and a separate
**long-term memory** (how the far past gets back into that context).

## 12.2 Positional encoding refresher: 3-D RoPE

A transformer sees an unordered set of tokens, so each token gets a position label.
In video it has three numbers, $(t, \text{row}, \text{col})$. **RoPE** (rotary
position embedding) splits each head's query/key vector into three groups, one per
coordinate. WorldPlay's default split of a 128-dim head is $16_t + 56_{\text{row}} + 56_{\text{col}}$.
WorldCrafter uses $44_t + 42 + 42$. Inside a group, coordinates are taken in pairs,
and pair $i$ is rotated by an angle proportional to the position:

$$ \theta_i = b^{-2i/d_g},\qquad \tilde q^{(i)} = R(p\,\theta_i)\,q^{(i)},\qquad R(\phi)=\begin{pmatrix}\cos\phi & -\sin\phi\\ \sin\phi & \cos\phi\end{pmatrix}. $$

**Why only the relative position survives.** Rotations are orthogonal, and
$R(a)^\top R(b) = R(b-a)$. So for a query at position $a$ and a key at position $b$:

$$ \big(R(a\theta)q\big)^\top\big(R(b\theta)k\big) = q^\top R(a\theta)^\top R(b\theta)\,k = q^\top R\big((b-a)\theta\big)\,k . $$

The score depends only on $b-a$, separately for time, row and column. That is why
the model "sees" *3 frames earlier, 2 rows up*.

**Fast and slow pairs.** Small $i$ rotates fast: it resolves small offsets. Large
$i$ rotates slowly: it encodes coarse, long-range position. Together they let
attention handle both near and far tokens. RoPE has only a mild *average* decay of
scores with distance; a strong content match can still win. **The real failure
mode is extrapolation.** A time gap far outside the training range (say 84 when
training never exceeded ~23) rotates the slow pairs to angles the model has never
seen, so it reads them unreliably. LLMs have the same problem with long contexts,
which is what Position Interpolation, NTK-aware scaling and YaRN fix.

RoPE is standard in open LLMs (Llama 2/3/4, Qwen 2/2.5/3, Mistral, Gemma, DeepSeek's
decoupled variant) and, in 3-D form, in video DiTs (Wan, HunyuanVideo). It has **no
learned parameters**, unlike a learned absolute table of size
$L_{\max}\times d$. The parameter saving is small; the real gains are relative
positions for free and no hard length limit. The original sinusoidal encoding is
different: it *adds* an absolute position vector to the input once, instead of
rotating $Q$ and $K$ inside every attention layer.

## 12.3 WorldPlay: retrieve raw frames and renumber them

WorldPlay's memory is made of five parts. Running example: 100 latents exist; at
second 4 the camera looked at the fridge; now the user turns back toward it and the
model must make latents 100–103.

| Part | What it is | Job |
|---|---|---|
| Archive | one tensor on the GPU | every generated latent + every camera pose, never deleted |
| Retriever | plain Python, `select_aligned_memory_frames` | chooses which 20 old latents the model sees |
| Position renumberer | RoPE slicing in the transformer | makes old latents look recent in time |
| Transformer (DiT) | HunyuanVideo-1.5, ≈8B | reads memory, generates the chunk |
| Camera branch (PRoPE) | second attention path in every block | encodes the true 3-D camera geometry |

### Step 1–2: the retriever fills 20 slots

Input: all stored poses and the **commanded** poses of the 4 latents about to be
made (known from the key press). Output: 20 latent indices. If the current index
is $\le 20$, all history is used. Otherwise:

| Rule | Picks | Example | Purpose |
|---|---|---|---|
| A — anchor | first chunk | 0–3 | the input image is never forgotten |
| B — recent | last 3 chunks | 88–99 | smooth motion |
| C — best old view | 1 chunk | 16–19 (the fridge) | long-term memory |

Rule C scores every past chunk start $h\in\{4,8,12,\dots\}$ older than the recent window by field-of-view
overlap. Place the upcoming camera at the origin and sample 50,000 points uniformly
in a ball of radius 8. Let $S_q$ be the points inside query camera $q$'s view cone
($60^\circ\times35^\circ$). Let $S_h$ be the points inside old camera $h$'s cone
**and** within distance 8 of it. Then

$$ \text{ov}(q,h)=\frac{|S_q\cap S_h|}{|S_q|},\qquad D(h)=\frac{1}{4}\sum_{q=c}^{c+3}\tfrac12\Big[\big(1-\text{ov}(q,h)\big)+\big(1-\text{ov}(q,h+2)\big)\Big]. $$

The chunk with the smallest $D(h)$ wins. Only **one** wins, because the budget is
$20-12=8$ latents and the anchor already takes 4. Worked cost: at $c=100$ there are
21 candidates, so $21\times4\times2=168$ overlap tests of 50,000 points each. That
**grows linearly with history**. The test ignores depth and occlusion (a fridge
behind a wall still counts), and it uses commanded, not actual, poses.

### Step 3: temporal reframing (renumbering *time* only)

Without reframing, the fridge latents sit 84 time steps from the new chunk: out of
distribution. So the 24 latents are lined up in chronological order and simply
counted:

| Real latent | 0–3 | 16–19 | 88–99 | **100–103** |
|---|---|---|---|---|
| RoPE $t$ | 0–3 | 4–7 | 8–19 | **20–23** |

**It is always 0–23.** The next chunk (104–107) gets a new context, e.g.
[0–3, 40–43, 92–103], again numbered 0–19, with the new chunk at 20–23. The video part
of the sequence never exceeds 24 latents ($\approx 24\times1{,}560\approx37{,}000$ tokens,
plus text). In code this is slicing the RoPE table with an offset
(`start_rope_start_idx`, `worldplay_1_5_transformer.py:1341-1359`). It works because
**training uses the same layout**: the trainer runs the same retriever on real
videos and packs [context; target] into one 24-latent sequence numbered 0–23. Row
and col are untouched: every latent has the same $30\times52$ grid. The cost of the
trick is that real elapsed time is lost.

### Step 4: two attention paths in every block

Real geometry comes from the second path. The video tokens compute $Q,K,V$ once;
two attentions run on them and are summed:

```python
q, k, v = project(tokens)
out1 = attention(rope(q), rope(k), v)                  # path 1: time/row/col (renumbered)
out2 = attention(P_i.T @ q, inv(P_j) @ k, inv(P_j) @ v) # path 2: PRoPE, no RoPE
out2 = P_i @ out2
tokens = tokens + proj1(out1) + proj2(out2)            # proj2 zero-initialised
```

$P_i$ is token $i$'s $4\times4$ projective camera matrix (lifted intrinsics × world-to-camera
pose; `prope/camera_rope.py:150-176`). The same algebra as RoPE gives a relative
quantity:

$$ (P_i^\top q)^\top (P_j^{-1}k) = q^\top \big(P_i P_j^{-1}\big)\,k , $$

and $P_iP_j^{-1}$ is the transform from camera $j$ to camera $i$. So attention scores
depend on *how the two cameras sit relative to each other*. **Time is renumbered;
geometry is never renumbered.** `proj2` starts at exactly zero
(`nn.init.zeros_(img_attn_prope_proj.weight)`), so on the first fine-tuning step the
pretrained video model is unchanged, and it learns gradually how much to trust
camera geometry. Keys enter separately: an 81-class action (9 move × 9 look) is
embedded like a timestep (last MLP layer zero-initialised), *added* to the timestep
embedding, and drives adaLN shift/scale/gate per latent.

### Step 5: the KV cache, built in two passes

Attention: each token emits a query (what it looks for), a key (what it contains)
and a value (what it hands over). Making one chunk takes several denoising steps.

1. **Pass 1, memory (once per chunk).** Input: the 20 clean memory latents at
   positions 0–19 with their true poses, at noise level 14/1000. Run them through
   the network once and save every block's $K,V$. Output: the memory KV cache.
2. **Pass 2, generation (4 steps distilled, 50 base).** Input: 4 noise latents at
   positions 20–23 + the cache + the text cache. Each step computes only the new
   tokens' $Q,K,V$ and attends to [text; memory; itself]. Output: 4 clean latents,
   appended to the archive.

The cache avoids recomputing ~31,000 memory tokens at every step. It is **thrown
away and rebuilt for every chunk**, because the next chunk has different latents
and different renumbered positions, and keys depend on position. An ordinary video
model's cache just grows. Text is encoded once per video; in this autoregressive
mode text tokens never attend to video. The released code decodes all latents in
**one VAE call after the rollout** (`worldplay_video_pipeline.py:1936`). The paper's
24 FPS streaming decode is not in the open code, and only the double-stream blocks
run at inference.

### Distillation without losing memory (Context Forcing)

A 4-step student is trained to match a slow teacher. If the teacher had no memory,
or different memory, "match the teacher" would be ill-posed. In Context Forcing the
student rolls out 4 chunks on its own memory. The memory-aware teacher scores them
with **the same memory minus those chunks**. This part is not in the released repo.

## 12.4 WorldCrafter: re-render memory from the upcoming camera

### Retrieval: a jointly covering set

Per chunk, take 4 of the next chunk's commanded poses (latent slots 2, 4, 6, 8). The
9 source latents are:

- `source[0]` = the newest latent; its camera is the reference frame.
- plus 8 chosen greedily (`repencoder/trajectory_fov.py:197-330`). Fill each target
  cone with a $10\times10\times10$ point grid at depth 0.1–30 m. Each round, add
  the candidate that most raises the **worst-covered** target, with frontier
  regions and new coverage as tie-breakers. It must overlap what is already
  covered.

The result is a set that covers all 4 views together, not the 8 most similar frames.
Chunk 0 has no history, so its memory is all zeros.

### The memory network is an adapted LagerNVS

LagerNVS (Meta) is a pretrained novel-view-synthesis model: photos + cameras in, a
new view out. Its encoder is a stack of layers, not separate inputs: a **DINO ViT-L**
(24 blocks, per-image appearance), then **VGGT-style** layers (24, alternating
per-view and all-view attention with a camera token per view, giving geometry).
Its decoder renders a queried camera. WorldCrafter keeps both halves and changes the
two ends:

| Part | LagerNVS | WorldCrafter |
|---|---|---|
| Input | RGB pixels | VAE latents $16\times48\times80$ |
| Front end | 14-px patchifier + DINO blocks 1–2 | new `input_layer.py`: un-normalise → resize to $44\times74$ → Conv2d $3{\times}3$, stride 2, $16\to1024$ |
| Front-end output | $22\times37=814$ tokens × 1024 | the **same** $22\times37$ grid |
| DINO 3–24, VGGT ×24 | ✓ | kept → scene code $R\in\mathbb R^{9\times814\times768}$ |
| Decoder | renders pixels | shallow decoder layers → **readout** (10 blocks, 12 heads); 4 target Plücker ray maps ($6\times384\times640$, 8-px patches = 3,840 queries) cross-attend into $R$ |
| Output | RGB | new Conv3d $768\to16$ → $M\in\mathbb R^{16\times4\times48\times80}$ |

The new front end is an adapter plug: it produces exactly the token grid DINO
block 3 expects, so everything downstream is reused. Training data are VAE latents
computed **once, offline** with the frozen Wan VAE and stored on disk. The loader
reads `data["vae_latent"]`; it never runs the VAE. Stage 3 warms up the encoder on
latents (5K iterations, DL3DV + filtered OSP, 16 GPUs). The paper doesn't state the
warm-up loss. Stage 4 adds the readout and trains encoder + readout + DiT + camera
branch jointly, **with only the denoising loss**: nobody says what a correct memory
frame looks like. The released weights carry 438 rank-64 low-rank adapters on the
encoder.

### The fixed 17 time slots

WorldCrafter also never lets time grow. Every chunk uses the same RoPE slots
(`streaming.py`: `torch.arange(17).split([1,4,2,1,9])`):

| $t$ | 0 | 1–4 | 5–6 | 7 | 8–16 |
|---|---|---|---|---|---|
| Content | sink (start frame) | memory $M$ | 2 mid history latents | latest latent | new chunk |
| Patchifier ($t{\times}h{\times}w$) | $1{\times}2{\times}2$ | $1{\times}2{\times}2$ | $2{\times}4{\times}4$ (coarser) | $1{\times}2{\times}2$ | $1{\times}2{\times}2$ |

The memory frames sit at $t=1$–4, "before" the history, yet they show the scene from
the cameras of the frames being generated *now*. Their time number is just a
**slot label**; training always put memory there. Which viewpoint they show is
carried by their pixels, rendered by the memory network. In code, $M$ fills Helios's
long-history slot (`latents_history_long=memory`). All context tokens get diffusion
timestep 0. The camera branch (UCPE/PRoPE: $5120\to640$, 5 heads, zero-init
`out_proj`) and text cross-attention apply **only to the noisy chunk**.

### Why this beats WorldPlay at revisits

WorldPlay hands the DiT raw frames from the **old** viewpoint. Attention must match
patches across the viewpoint change itself, guided by PRoPE ("this is a doorway
photo; draw the fridge from the counter"). WorldCrafter does that geometric work
beforehand, in a network built for it, and hands the DiT frames already rendered
from the **new** viewpoint ("trace this sketch"). The cost is about 0.06 s per chunk
(encoder 0.049 s + readout 0.013 s).

## 12.5 World-T³: memory in the weights

When a block leaves the 21-latent window, each of the 30 layers writes one
association: key $k=\phi_K(\Pi)$ from the block's Plücker ray map (where it was seen
from) and value $v=\phi_V(h)$ from its clean hidden state (what the layer saw). With
features $\varphi_i=\mathrm{gelu}(W_1 k_i)$ and $W_1$ fixed, the memory $W_2$ solves a
weighted ridge regression over **all** past writes:

$$ W_2^\star=\arg\min_{W_2}\sum_{i\le j} w_i\,\|v_i-W_2\varphi_i\|^2+\lambda\|W_2-W_2^{(0)}\|_F^2,\qquad \lambda=10^{-3}. $$

Recursive least squares gives the exact solution at constant cost per write, by
tracking $P=(\sum_i w_i\varphi_i\varphi_i^\top+\lambda I)^{-1}$:

$$ g=\frac{P\varphi}{w^{-1}+\varphi^\top P\varphi},\qquad W_2\leftarrow W_2+(v-W_2\varphi)\,g^\top,\qquad P\leftarrow P-g\,\varphi^\top P . $$

$P\varphi$ *whitens* the key: directions already seen get a small gain, new
directions a large one. So a smooth camera path doesn't overwrite earlier views,
which is the failure of gradient-step TTT. Reading is $m=W_2\,\mathrm{gelu}(W_1\phi_K(\Pi_b))$,
injected as $h\leftarrow h+\gamma\odot W_{\text{out}}m$ with $\gamma$ starting near 0. In
training, the 14 writes per 63-latent clip are unrolled inside autograd, so the
denoising loss teaches what to write and how to read.

## 12.6 How long, how many GB, how long kept

All three keep memory **only in GPU RAM, for one session**; nothing is saved to disk.

| | WorldPlay | WorldCrafter | World-T³ |
|---|---|---|---|
| Exact window | 20 latents (last 12 ≈ 2 s + anchor + 1 retrieved chunk) | sink + 2 mid + latest + 4 memory | 21 latents ≈ 5 s |
| Long-term store | growing archive | growing archive | fixed $(W_2,P)$ per layer |
| Can reach | whole session | whole session | whole session, but fixed capacity |
| Tested to | ≈ 30 s (paper's own limit) | 33–103 s loops | 10 s clips (revisits ≈ 6–9 s past the window) |
| Archive growth | $32\cdot30\cdot52=49{,}920$ values/latent = 0.1–0.2 MB; 6 latents/s → **2–4 GB/h** | $16\cdot48\cdot80=61{,}440$ values = 0.25 MB (fp32); 4.4 latents/s → **≈ 4 GB/h** | **0** (size not reported; ≈ 2.3 GB fp32 if width 3072, an estimate) |
| Peak GPU (1×B200, World-T³ Table 1) | **110 GB** (as HY-World 1.5) | not reported (14B DiT ≈ 29 GB weights alone) | **54 GB**, constant |
| Memory time cost | retrieval grows with history | selection grows slowly; encoder constant 0.06 s/chunk | ≈ 24 ms/block, constant |

WorldPlay's 110 GB is its own peak, measured by the World-T³ authors on one GPU. It
comes mostly from co-resident models (8B DiT, Qwen2.5-VL-7B text encoder, SigLIP,
ByT5, VAE), the ~31K-token memory KV cache, and decoding the whole video at the
end. It is normally spread over 8 GPUs. The archive itself is small; the real
costs are retrieval time (WorldPlay), an extra network (WorldCrafter) and an
unmeasured capacity ceiling (World-T³).

## 12.7 ORBIA: an independent benchmark, step by step

**Building the test set (once, hidden from the models).**

1. Start from 110K candidate clips; keep frame 1 as the input photo.
2. Compute its depth map.
3. Mark landmarks: Qwen proposes names, SAM 3 outlines and tracks them, humans check.
4. For some cases, keep a real later frame at a query pose $P_q$.
5. Assign a leave-and-return path (forward–back, lateral, yaw, arc, orbit, peek-and-return).
6. Caption it with a VLM.

300+ hours of curation leave 720 cases: 480 short (≈ 22 s, 1 return) and 240 long
(60 s, 3 returns), at 720p and 16 FPS.

**Inference.** Every model gets the same photo, caption and path. An adapter maps
the path to its controls (poses, keys or text). The model generates the video.
Depth Anything 3 then recovers the generated camera path and depth, and SAM 3.1
tracks the landmarks.

**The six scores.** Each is 0–100 and weighted
$0.30\,\bar x_{\text{short}}+0.70\,\bar x_{\text{long}}$, so 60 s cases dominate. The
raw-to-0–100 scaling is in an appendix that wasn't accessible.

| Score (weight) | Computed as | WorldCrafter-Fast / WorldPlay |
|---|---|---|
| Control (25%) | recovered vs commanded path: align to frame 0, fit one scale, per-frame rotation angle and position error (+ action accuracy for key models) | 85.79 / **45.26** |
| Quality (25%) | standard per-frame/video quality scorers | 73.26 / 72.06 |
| Input preservation (10%) | vs the **real** photo: PSNR/SSIM/LPIPS/DINO at the return pose, depth AbsRel, DINO cosine of SAM-tracked landmark cut-outs at 4 times | 78.21 / 66.84 |
| Persistence (10%) | vs the model's **own** first visit $t_1$ at the return $t_2$: same-pose image + depth metrics, reprojected DINO/depth at nearby poses, surface F-score | 84.77 / 69.84 |
| 3-D consistency (10%) | cross-view warped depth AbsRel and DINO, 4×4 regional scale spread, 3DGS fit on 64 frames rendered at 16 held-out | 70.72 / 70.34 |
| Stability (20%) | metrics in 5 s windows: average level + retention of first-window quality | 86.85 / 77.32 |

$$ S = 0.25\,C + 0.25\,Q + 0.10\,(I+P+G) + 0.20\,T $$

Worked check:

$$ \text{WorldCrafter: } 21.45+18.32+23.37+17.37=80.50,\qquad \text{WorldPlay: } 11.32+18.02+20.70+15.46=65.50 . $$

**Decomposing the 15-point gap:** control $0.25\times40.53\approx10.1$, stability
$\approx1.9$, persistence $\approx1.5$, input $\approx1.1$, quality $\approx0.3$, 3-D
$\approx0.04$. So "WorldCrafter wins ORBIA" is mostly "WorldCrafter follows the
camera". Persistence is self-referential: a model that consistently invents the
wrong stove still scores well.

## 12.8 Are the three papers comparable?

Mostly no. Each wins on its own benchmark, with different scenes, resolution
(480p / 384×640 / 1280×704), horizon, reference and hardware. The fair pairs:

| Pair | Shared test | Result |
|---|---|---|
| WorldCrafter vs WorldPlay | WorldCrafter's 145-image set + ORBIA | PSNR 18.02 vs 12.98; RotErr 13.5° vs 34°; ORBIA 80.50 vs 65.50 |
| World-T³ vs WorldPlay | World-T³'s 120 clips, 1 B200 | PSNR 18.31 vs 10.84 dB; RotErr 1.08° vs 12.9° |
| WorldCrafter vs World-T³ | **none** | unknown |

World-T³'s PSNR compares the return view with the **real** frame, with no
re-alignment. About 11 dB means mostly unrelated images; 18 dB means the same scene
with visible differences. +7.5 dB means $10^{0.75}\approx5.6\times$ lower MSE. Wrong camera
following (12.9°) is part of WorldPlay's penalty there too. **Never put the three
headline PSNRs (18.94 / 20.87 / 18.31) in one chart.**

**Is WorldPlay's memory just weaker?** As a mechanism, yes: one past chunk (16
frames from one moment), an occlusion-blind test, and raw frames from the wrong
viewpoint. But its measured gap is inflated by poor camera control. Retrieval uses
commanded poses, so if the video went elsewhere, even perfect retrieval fetches the
wrong view. And raw frames are pixel-exact when retrieval hits. A cheap experiment:
swap WorldPlay's single-chunk retrieval for a WorldCrafter-style covering set
(`retrieval_context.py`, `memory_frames=20`).

## 12.9 Flow matching, samplers, and what "no CFG" means

All three are **flow-matching** models, not DDPM/DDIM (see Chapter 6). Training
mixes data and noise along a straight line and regresses the velocity:

$$ z_t=(1-t)\,z_0+t\,\varepsilon,\qquad v^\star=\varepsilon-z_0 . $$

Sampling integrates the learned ODE from noise to data:

| | Full model | Fast model |
|---|---|---|
| WorldPlay | Euler (`FlowMatchDiscreteScheduler`, shift 5), 50 steps, CFG 6 | Context-Forcing student, 4 steps, CFG 1 |
| WorldCrafter | 50 steps, CFG 5 (scheduler from checkpoint config; code supports Euler/UniPC/DMD) | DMD, 6 steps = 2 per resolution stage ($12{\times}20\to24{\times}40\to48{\times}80$), CFG 1 |
| World-T³ | Stage-2 model, 50 steps | dual-teacher DMD, 4 steps (indices 0, 12, 24, 36 of 48) |

Classifier-free guidance runs the model with and without the condition and
extrapolates (Chapter 7):

$$ \hat v = v_\varnothing + s\,(v_c - v_\varnothing),\qquad s=1\ \Rightarrow\ \hat v=v_c . $$

**CFG 1 does not mean "no text".** The prompt still enters every block through
cross-attention. Scale 1 just skips the second, unconditional run, so it is twice as
fast. The distilled student learned to reproduce a *guided* teacher, so guidance is
baked into its weights. World-T³'s Stage-1 CFG is on the camera (dropped 5% of the
time), not the text.

## 12.10 Several models on one GPU

Generation needs several networks loaded at once. For WorldCrafter: umT5 text
encoder (once per prompt), memory encoder + readout (once per chunk), the 14B DiT
(every step), the VAE decoder (per chunk) and an optional Qwen3-VL captioner. They
run **in sequence**, because each needs the previous one's output:

```
text encoder (once) → [ memory encoder → DiT × N steps → VAE decode ] → next chunk
```

Sharing a GPU never corrupts results: each model has its own weights. The binding
constraint is **memory**: all weights plus the running model's activations and
caches must fit. Fixes are offloading idle models to CPU, lower precision, or more
GPUs. Speed suffers only if models actually run at the same moment and share
compute. With several GPUs the work is split, not handed out one model per GPU:
WorldPlay shards one forward pass's tokens across 8 GPUs (sequence parallelism with
Ulysses all-to-all). WorldCrafter-Fast's 4-GPU split wasn't checked in code.

## 12.11 Camera geometry with explicit coordinate frames

All three models are steered by a camera. Every formula below is only meaningful
once you say **which coordinate frame** each vector is written in, so this section
fixes the notation used for the rest of the chapter.

| Symbol | Meaning |
|---|---|
| $W$ | the **reference ("world") frame**: one fixed coordinate system shared by many frames. In practice it is *one chosen camera's frame*; which one differs per model (§12.13). |
| $C_i$ | the **camera frame** of frame $i$: origin at the camera centre, $z$ = viewing direction, $x$ = image right, $y$ = image down (OpenCV). |
| $L_p$ | the **ray-local frame** of patch $p$ (UCPE only): origin at the camera centre, $z$-axis along patch $p$'s own ray. |
| $X^W, X^C$ | the *same* 3-D point written in $W$ or in $C$. The superscript is the frame. |
| $o^W$ | the camera centre written in $W$. In its own frame it is always $(0,0,0)$. |
| $d^C, d^W$ | a pixel's unit ray direction written in $C$ or in $W$. |
| $R, T$ | the pose, world-to-camera: $X^C = R X^W + T$. Defined relative to $W$. |
| $K$ | the intrinsics (lens + sensor). Maps $C$ to pixels. **Not tied to $W$**: it belongs to the camera. |

### The projection chain

① pose, $W\to C$ (metres, camera's own frame):

$$ X^C = R\,X^W + T $$

② lens, $C\to$ homogeneous pixel coordinates:

$$ K X^C = \begin{pmatrix} f_x x_c + c_x z_c \\ f_y y_c + c_y z_c \\ z_c\end{pmatrix} $$

③ perspective divide, giving the 2-D pixel:

$$ u = f_x\frac{x_c}{z_c}+c_x,\qquad v = f_y\frac{y_c}{z_c}+c_y $$

The $4\times4$ matrix $P = \mathrm{lift}(K)\,[R\,|\,T]$ does ① and ② in one product.
The divide ③ is **not** in $P$, because it isn't linear. It is what makes far things
small: every point on one viewing ray lands on the same pixel. PRoPE uses $P$ as a
linear operator and never divides. Plücker and UCPE go the other way (pixel → ray,
via $K^{-1}$), so they never need the divide either.

### Why $K$ exists, and why it is normalised

Camera coordinates are metres; pixels are sensor indices. $f_x, f_y$ are the focal
length **in pixels** (focal length in mm ÷ pixel size in mm), and $(c_x, c_y)$ is where
the optical axis hits the sensor, roughly the image centre.

*Worked example.* $f = 4$ mm on $2\,\mu$m pixels gives $f_x = 2000$ px. A point at
$X^C = (0.5, 0, 2)$ m lands at $u = 2000\cdot 0.5/2 + 960 = 1460$. Zoom to $f=8$ mm
and it lands at $1960$, off a 1920-wide image. Same pose, different $K$, different image.

$f_x$ in pixels changes with resolution alone: 2000 at 1920 px wide, 667 at 640 px
wide, for the same lens. Dividing by the width gives $1.04$ in both cases, which
describes only the field of view. Training data mix many cameras and resolutions, so
the models normalise $K$. WorldPlay divides $f_x, f_y$ by image size and sets the
principal point to 0. WorldCrafter's PRoPE code maps $c_x \mapsto c_x/\text{width} - 0.5 \approx 0$.

### Two ways to write a pose, and why $T$ is not the camera's location

$$
\text{w2c: } X^C = R X^W + T, \qquad \text{c2w: } X^W = R^\top X^C + o^W .
$$

Two substitutions into w2c give the meaning of $T$ and the camera centre:

$$
X^W = 0 \;\Rightarrow\; X^C = T ,
$$

so $T$ is **where the world origin appears, seen from the camera**. And since the camera centre has coordinates $0$ in its own frame,

$$
0 = R\,o^W + T \;\Rightarrow\; o^W = -R^{-1}T = -R^\top T .
$$

| Camera | $o^W$ | $R$ (rows) | $T$ (w2c) | Meaning of $T$ |
|---|---|---|---|---|
| 2 m right of the origin, not rotated | $(2,0,0)$ | $I$ | $(-2,0,0)$ | "the world origin is 2 m to my left" |
| same spot, turned to face $-x$ (back at the origin) | $(2,0,0)$ | $(0,0,1),(0,1,0),(-1,0,0)$ | $(0,0,2)$ | "the world origin is 2 m straight ahead" |

Check the second row: $R^\top T = \sum_k T_k\,(\text{row } k \text{ of } R)^\top = 2\cdot(-1,0,0)^\top$, so $o^W = -R^\top T = (2,0,0)$. **Same location, different $T$**: $T$ depends on the rotation too.
Always recover the location as $o^W = -R^\top T$.

## 12.12 Four ways to hand the camera to a network

| Encoding | Built from | Granularity | Written in | How the network uses it | Used by |
|---|---|---|---|---|---|
| Raw $K,R,T$ | — | ~16 numbers per frame | $R,T$ relative to $W$ | MLP; must learn projection maths itself | none of the three |
| Plücker ray map | $K,R,T$ | 6 numbers per pixel / latent cell | $W$ | image-like input (embedding, adaLN, memory key, readout queries) | World-T³; WorldCrafter memory readout |
| PRoPE matrix $P$ | $K,R,T$ | one $4\times4$ per frame | maps $W\to$ pixels of $C_i$; only $P_iP_j^{-1}$ used | multiplies $Q,K,V,O$ in attention | WorldPlay DiT |
| UCPE ray frame $M_p$ | lens model, $R,T$ | one $4\times4$ per token | maps $W\to L_p$; only $M_iM_j^{-1}$ used | multiplies half of each head's $Q,K,V,O$ | WorldCrafter DiT |

**Why rays beat raw $K,R,T$.** Raw numbers have mixed scales ($f_x\sim 1$–$2000$, $T$
in metres, $R\in[-1,1]$), nothing ties them to a pixel, and changing $W$ or the units
changes every number without changing the view. A ray map computes the geometry
**exactly, outside the network, for every token**: "this token looks along this
line". Lens and resolution disappear into the directions. One centre ray is not
enough: it misses roll (spin about the optical axis) and the field of view.

### Plücker rays: everything in $W$

For pixel $(u,v)$ of camera $i$:

$$ d^C = \frac{K^{-1}[u,v,1]^\top}{\|K^{-1}[u,v,1]^\top\|},\qquad d^W = R^\top d^C, $$

$$ o^W = -R^\top T,\qquad m^W = o^W \times d^W . $$

In words: $d^C$ is the ray direction in the camera frame (uses $K$); $d^W$ is the same
direction in $W$ (uses $R$); $o^W$ is the camera centre in $W$ (uses $R$ and $T$); $m^W$
is the moment, in $W$.

and the map stores $(d^W, m^W)\in\mathbb R^6$ (WorldCrafter's code stores the order $(m,d)$).
$K$ and $R$ give the direction; **$T$ enters only through $o^W$, hence through $m$**
(a direction has no position).

*Why the moment names the line, not a starting point.* Every point of the ray is
$p^W = o^W + s\,d^W$, so

$$
p^W\times d^W = o^W\times d^W + s\,(d^W\times d^W) = o^W\times d^W .
$$

Every point on the line gives the same $m$. The ray physically starts at the camera
centre $o^W$; the $W$ origin is only the point $m$ is measured from. $\|m\|$ is the
distance from the $W$ origin to the line, and $m$ is perpendicular to the plane
through the origin and the line.

*Numbers.* $d^W=(0,0,1)$ from $o^W=(2,0,0)$: $m = (2,0,0)\times(0,0,1) = (0,-2,0)$.
From the point $(2,0,3)$ further along: still $(0,-2,0)$. From $o^W = 0$: $m=0$, so the
same direction but a different line. $(o,d)$ would also be valid, but the same line
has many $(o,d)$ descriptions and exactly one $(d,m)$. Within one image all rays share
$o^W$, so the full map still pins the camera centre: all the lines meet there.

**Why it must be $W$ and not $C_i$.** In its own frame every camera has $o^C = 0$ and
$d^C = K^{-1}[u,v,1]$, so every frame would give the same map, with no pose
information. Since moving $W$ changes every value, each model fixes one $W$.

**As a memory key (World-T³).** The same pose gives the same map, and nearby poses
give similar maps. Values match only for the *same lines*, not for two cameras seeing
one object from different places, so recall works when you return to roughly the same pose.

### PRoPE (WorldPlay): relative geometry inside attention

$$ P_i = \mathrm{lift}(K_i)\,[R_i\,|\,T_i] $$

is a $4\times4$ matrix mapping $X^W$ to the homogeneous pixel coordinates of camera $i$ (no divide). Then

$$ q'_i = P_i^\top q_i,\qquad k'_j = P_j^{-1}k_j,\qquad v'_j = P_j^{-1}v_j, $$

$$ \text{out}_i = P_i\sum_j \mathrm{softmax}_j(q'_i\cdot k'_j)\,v'_j . $$

$$
q'_i\cdot k'_j = q_i^\top\big(P_iP_j^{-1}\big)k_j,\qquad P_iP_j^{-1} = \text{camera } j \to \text{camera } i .
$$

**$W$ cancels.** Move the reference by a rigid $G$, so every $[R|T]$ becomes $[R|T]\,G^{-1}$:

$$
P_iG^{-1}\big(P_jG^{-1}\big)^{-1} = P_iG^{-1}G\,P_j^{-1} = P_iP_j^{-1}.
$$

WorldPlay applies $P$ to **all 128 dims** of each head (32 copies of the $4\times4$
block), in a separate attention branch **without RoPE**; a second, normal branch
carries the 3-D RoPE. Outputs are added; the PRoPE projection is zero-initialised.
Memory latents use **their own original $P$** (old camera); new tokens use theirs.

### UCPE (WorldCrafter): one frame per ray

For token $p$ of camera $i$ (with $W$ = the first frame of the chunk being generated):

$$ d^C = \mathrm{UCM\text{-}unproject}(\text{token centre};\ \mathrm{FoV},\xi),\qquad d^W = R_{c2w}\,d^C , $$

($d^C$ in $C_i$, $d^W$ in $W$). The axes of $L_p$, written in $W$:

$$ z = d^W,\qquad x = \frac{y_{\text{cam}}^W\times z}{\|y_{\text{cam}}^W\times z\|},\qquad y = z\times x , $$

$$ R_{\text{ray}} = [x\ y\ z],\qquad M_p = \begin{pmatrix} R_{\text{ray}}^\top & -R_{\text{ray}}^\top o^W\\ 0 & 1\end{pmatrix}, $$

where $y_{\text{cam}}^W$ is camera $i$'s $y$-axis written in $W$ (2nd column of $R_{c2w}$).
$M_p$ maps $X^W\to X^{L_p}$; $T$ enters through $-R_{\text{ray}}^\top o^W$. No $K$ matrix
appears: the lens is in $d^C$. Like PRoPE, only $M_iM_j^{-1}$ reaches the score, so
the choice of $W$ cancels.

**UCM vs pinhole.** Pinhole uses $d^C\propto K^{-1}[u,v,1]$ (a flat image plane). The
unified camera model projects onto a unit sphere first, then onto the image plane
from a point shifted by $\xi$. $\xi = 0$ is the pinhole model; larger $\xi$ models
wide-angle and fisheye lenses.

**The split head.** In WorldCrafter's camera branch each 128-dim head is split:
dims 0–63 are multiplied by the ray frame, dims 64–95 get column RoPE, dims 96–127
get row RoPE. **There is no time RoPE**: tokens of different latent frames are told
apart by their ray frames, since each latent frame has its own pose. Because a dot
product is a sum over dimensions,

$$ \text{score}(i,j) = \underbrace{q_i^{\text{cam}\top}(M_iM_j^{-1})k_j^{\text{cam}}}_{\text{dims 0–63: ray } j \text{ relative to ray } i} + \underbrace{f(\text{col}_i-\text{col}_j)}_{\text{dims 64–95}} + \underbrace{g(\text{row}_i-\text{row}_j)}_{\text{dims 96–127}}, $$

and **one softmax** over the total gives weights that depend on all three at once.
The branch is 640-d with 5 heads, sees **new-chunk tokens only**, runs in parallel
with the main 3-D-RoPE self-attention, and its `out_proj` is zero-initialised.

**Absmap ("relray + absmap").** Relative frames alone cannot tell up from down, so
each token also gets an absolute cue: the world "up" direction seen in its ray frame
(2 numbers) and the ray's latitude $\operatorname{atan2}(-Y,\sqrt{X^2+Z^2})$ of $d^W$
(1 number). A linear `cam_encoder` embeds them and adds them to the tokens before the
branch's $Q,K,V$. This cue is absolute with respect to $W$'s vertical axis.

**Is transform-in-attention standard?** It is one family (GTA, PRoPE, UCPE). The more
common choice in video models is to add or concatenate a Plücker map to the tokens,
or use it to modulate features.

### CamAdaLN (World-T³)

$\Pi$ is the Plücker map in $W_0$ (frame 0 of the whole video), $6\times44\times80$ per latent, and

$$
h \leftarrow (1+\gamma(\Pi))\odot h + \beta(\Pi),
$$

per token and in every block, from a rank-512 module with zero-initialised output.

### Which grid the rays live on

| Encoding | Pose used | Grid | Frame $W$ |
|---|---|---|---|
| UCPE (WorldCrafter DiT) | one per latent frame (every 4th video frame) | DiT token grid $24\times40$ | first frame of the chunk being generated |
| Plücker (WorldCrafter readout) | 4 target poses of the new chunk | pixel grid $384\times640$, fixed nominal intrinsics → $8\times8$ conv → $48\times80$ queries | camera of the newest history latent, translations ÷ scene scale |
| Plücker (World-T³) | one per latent frame | latent grid $44\times80$ | frame 0 of the whole video |
| PRoPE (WorldPlay) | one per latent frame | — (one matrix per frame) | trajectory frame (cancels) |

Rays are always computed for the **video frame** a latent stands for, on a grid
chosen to match the tokens they condition, never on the VAE latent's content.

## 12.13 Which coordinate frame each step runs in, per model

**WorldPlay** (checked in code)

| Step | Frame | Details |
|---|---|---|
| Pose input | $W_{\text{traj}}$ = the trajectory file's frame (first pose = start camera) | w2c per latent, read as given (`generate.py: pose_to_input`) |
| Retrieval | the **query camera's frame** $C_{\text{query}}$ | poses re-expressed relative to the upcoming camera; 50,000 points in a radius-8 ball around it |
| PRoPE branch | $W_{\text{traj}}$, but it cancels | memory latents keep their original $P$; new tokens use the new $P$ |
| Main RoPE | no 3-D frame | renumbered time 0–23 + row, col |
| Keys | no frame | 81 classes → adaLN |

**WorldCrafter** (checked in code): three different reference frames.

| Step | Frame | Details |
|---|---|---|
| Global trajectory | $W_{\text{video}}$ = first frame of the whole video, metric | `camera.py: build_trajectory` multiplies every pose by the inverse of the start pose |
| Retrieval | $W_{\text{video}}$ | $10\times10\times10$ point grids in the 4 target cones |
| Memory encoder (past cameras) | $W_{\text{src}}$ = camera of the newest history latent | all 9 source + 4 target c2w multiplied by inverse(source[0]); translations ÷ scene scale; each source → an 11-number token (position 3, quaternion 4, 2 FoV angles, 2 scale values; `repencoder/camera.py`) |
| Memory readout (future cameras) | $W_{\text{src}}$ | Plücker $(m,d)$ on a $384\times640$ grid |
| DiT camera branch (UCPE) | $W_{\text{chunk}}$ = first frame of the chunk being generated | `ucpe/bridge.py: _relative_pose_chunk`; new-chunk tokens only |
| Memory frames + history in the DiT | **no camera at all** | memory is already rendered from the new chunk's cameras; mid/latest history is recent |

**World-T³** (paper): every camera use (CamAdaLN, memory write keys, memory read
keys) is in $W_0$ = frame 0 of the whole video. One fixed frame is essential: write
keys from evicted blocks and read keys from the new block must be comparable over
the entire rollout. That is the price of an absolute (Plücker) key; relative
encodings (PRoPE, UCPE) don't pay it.

## 12.14 Discrete keys and Dual Action (WorldPlay only)

WorldCrafter's keyboard is only a UI that becomes a camera trajectory; World-T³ takes
a trajectory. Only WorldPlay feeds keys to the model:

$$ \text{action} = 9\cdot\text{move\_id} + \text{look\_id}\in\{0,\dots,80\}, $$

$$ \text{vec} = \text{time\_in}(t) + \text{action\_in}(\text{action}), $$

with move $\in$ {none, W, A, S, D, 4 diagonals} and look $\in$ {none, ←, →, ↑, ↓, 4
diagonals} (`generate.py:41-51`). `action_in` is a sinusoid embedding + MLP with a
zero-initialised last layer; `vec` drives adaLN shift/scale/gate per latent.

**How it learns what "W" means.** Purely from pairs. Game recordings have real key
presses. Posed videos get keys *derived* by thresholding the pose change between
latents (forward beyond a threshold → W, rotation $>0.05^\circ$ → a look key).
Key-only videos get poses derived as fixed steps (0.08 units and $3^\circ$ per latent).

**Why both keys and poses.** Keys are scale-free and train stably but can't say "how
far". Poses are exact and are needed for retrieval, but pose-only training is
unstable because pose scale differs between datasets. Keys go to adaLN; poses go to
PRoPE and the retriever.

## 12.15 Inside one DiT block, per model

Modulation: a conditioning vector produces *shift, scale, gate*; normalised features
are scaled and shifted, and a layer's output is multiplied by the gate before the
residual add.

```
WorldPlay (image stream of a double-stream block)
  vec = time_in(t) + action_in(keys)          -> shift1,scale1,gate1, shift2,scale2,gate2
  x = LN(h)*(1+scale1)+shift1 -> Q,K,V (+QK-norm)
  A = attn(RoPE(Q), RoPE(K), V)  over [text KV ; memory KV ; own]
  B = P * attn(Q P^T, K P^-1, V P^-1)          # no RoPE
  h = h + gate1 * (proj_A(A) + proj_B(B))      # proj_B zero-init
  h = h + gate2 * MLP(LN(h)*(1+scale2)+shift2)

WorldCrafter (one of 40 Wan-style blocks, adaptation_method="parallel")
  temb per token: t for new chunk, 0 for context -> shift,scale,gate, c_shift,c_scale,c_gate
  x = LN(h)*(1+scale)+shift
  A = self-attn over ALL tokens, RoPE(t,row,col)
  B = UCPE camera attn, new-chunk tokens only (absmap added; 640-d, 5 heads; out_proj zero-init)
  h = h + gate * (A + B)
  h = h + cross_attn(LN(h), umT5 text)         # new chunk only
  h = h + c_gate * FFN(LN(h)*(1+c_scale)+c_shift)

World-T3 (one of 30 blocks, from the paper's Fig. 3)
  h = h + gate * blockcausal_attn(window: sink + 5 recent blocks + new block)
  h = CamAdaLN(h, Plucker)                     # zero-init output
  h = h + gamma * W_out * W2 gelu(W1 phi_K(Plucker))   # gamma starts ~0
  h = h + cross_attn(h, T5 text)
  h = h + gate * FFN(h)
```

WorldPlay's text has its own stream; in autoregressive mode it is computed once and
only supplies keys/values. World-T³'s normalisation details are unknown (no code).

## 12.16 Training recipes, stage by stage

Unless a stage is a distillation stage, the label is the real next frames of a
training video and the loss is flow matching, $\|v_\theta(z_t) - (\varepsilon - z_0)\|^2$.

**WorldPlay** — base HunyuanVideo-1.5 (480p image-to-video, ≈8B).

| Stage | What is trained | Data / details |
|---|---|---|
| 1 Action control | key embedding + PRoPE branch (both zero-init); bidirectional action model (30K it), then block-causal, chunk-wise AR with per-chunk noise levels (30K more) | ≈320K clips (walking video, re-rendered DL3DV revisits, Unreal scenes, game recordings); Adam, lr $10^{-5}$, batch 64 |
| 2a Memory teacher | bidirectional model generating 4 chunks given retrieved context latents (context noise in $[0,0.2]$, loss on the 4 chunks) | becomes the Context-Forcing teacher |
| 2b AR + memory | reconstituted memory + temporal reframing | up to 160 latents (32→64→96→128→160); released trainer: 80% packed [20 context; 4 target], 20% plain windows |
| 3 Context Forcing | 4-step student, no CFG | 2K it, batch 64; lr $10^{-6}$ student / $2\cdot10^{-7}$ critic |
| (tech report) RL | WorldCompass rewards, DiffusionNFT | not in the ICML numbers |

**WorldCrafter** — base Helios-base (chunk-wise AR, Wan 2.1-14B layout: 40 blocks,
width 5120, 40 heads). Helios could already continue a video chunk by chunk from a
compressed history; it had no camera control and no 3-D memory.

| Stage | What is trained | Data / details |
|---|---|---|
| 1 Context adaptation | Helios's 16-latent compressed long history replaced by a 4-frame memory slot (new `patch_memory`), filled with 4 random real past frames; DiT fine-tuned | 760K OSP clips, 5K it, 32 GPUs, batch 32 |
| 2 Camera control | UCPE branch (zero-init `out_proj`) only; DiT frozen | 40K OSP + 6K DL3DV; poses from Depth Anything 3 |
| 3 Memory warm-up | LagerNVS encoder with the new latent input layer | DL3DV + OSP, 5K it, 16 GPUs (loss not stated) |
| 4 Joint | + readout; memory net + readout + DiT + camera branch, denoising loss only | 8K it, then + MIND synthetic 1K |
| Distillation | DMD on the 3-level pyramid, 2 steps per level; high-noise / low-noise students ("5+1") | Fast: 6 steps, CFG 1, 16 FPS on 4 GPUs |

Released Base = rank-128 LoRA (623M) + camera adapter (525M) on frozen Helios weights.
Each input segment has its own **patchifier**: a Conv3d with kernel = stride, so it
cuts the latent into non-overlapping patches and projects each to a 5120-d token.
Most use $1\times2\times2$; the mid history uses $2\times4\times4$ (fewer, coarser
tokens). All context tokens get diffusion timestep 0 ("clean").

**History corruption (code only).** In training, 90% of the time the history latents
get noise with $\sigma\sim U(0,1/3)$ plus a saturation jitter with factor in
$[0.7, 2.0]$. Why: at inference the history is the model's *own*, imperfect output.
If training only ever showed perfect history, small errors would compound (exposure
bias). Damaged history teaches the model to use history as a hint, not as truth. At
inference the image latent also gets small noise ($\sigma\approx0.111$–$0.135$). This is
WorldCrafter's cheap alternative to training on its own rollouts.

**World-T³** — base Wan2.2-TI2V-5B (30 layers, width 3072); no code.

| Stage | What is trained | Details |
|---|---|---|
| 1 Bidirectional camera SFT | LoRA r256 ($\alpha$ 16) on attention + FFN, rank-512 CamAdaLN; camera dropped 5% (CFG) | 21-latent clips, lr $5\cdot10^{-5}$; later teacher #1 |
| 2a Block-causal | same modules; 3-latent blocks, 21-latent window; masked teacher forcing | 10K it |
| 2b Memory | merge LoRA; add TTT memory; fine-tune the whole DiT + camera + memory (memory lr ×15); 14 RLS writes unrolled in autograd | 15K it, 63-latent episodes incl. forward→reverse→forward; $\lambda=10^{-3}$; teacher #2 |
| 3a Consistency distillation | student from 2b, toward steps 0, 12, 24, 36 of 48 | 2.5K it, EMA 0.99 |
| 3b Dual-teacher DMD | two frozen teachers, each with its own critic | 800 it; final = EMA |

**Why distil at all.** 50 steps × CFG (two passes) is far too slow for real time.
4–6 steps with no CFG gives 24 FPS (WorldPlay, 480p), 16 FPS on 4 GPUs (WorldCrafter),
20.6 FPS at $1280\times704$ on one B200 (World-T³).

## 12.17 DMD: student, teacher, critic

All three networks share the same architecture.

| | Student | Teacher ("real score") | Critic ("fake score") |
|---|---|---|---|
| Starts as | copy of the teacher (or a pretrained AR model) | the pretrained slow model | copy of the teacher, *not* an EMA of the student |
| During training | updated by the DMD gradient | frozen | updated every iteration by flow matching **on the student's outputs** |
| Answers | — (generates) | "a real video here would look like $\hat x_{\text{real}}$" | "a student video here usually looks like $\hat x_{\text{fake}}$" |

One iteration:

1. The student generates a clip $x$ (on its own outputs, chunk by chunk). $x$ keeps its
   gradient path to the student's weights. It is generated **once**, then only noised.
2. Noise it at a random level: $x_t = (1-t)\,x + t\,\varepsilon$.
3. Without gradients: $\hat x_{\text{real}} = \text{teacher}(x_t)$, $\hat x_{\text{fake}} = \text{critic}(x_t)$.
4. Student update with the fixed vector $g = \hat x_{\text{fake}} - \hat x_{\text{real}}$:

$$
\mathcal L_{\text{student}} = \tfrac12\big\|x - \operatorname{sg}(x - g)\big\|^2
\quad\Rightarrow\quad \frac{\partial\mathcal L}{\partial x} = x - (x-g) = g .
$$

   Stepping against $g$ moves $x$ toward $\hat x_{\text{real}}$ and away from $\hat x_{\text{fake}}$.
   The stop-gradient trick is just a way to inject a hand-computed gradient into autograd.

5. Critic update on the detached clip, ordinary flow matching:

$$
\mathcal L_{\text{critic}} = \big\|\text{critic}(x_t,t) - (\varepsilon - x)\big\|^2 ,
$$

   where $\varepsilon - x$ is the velocity from the clean clip to its noise. This keeps the
   critic a diffusion model *of the student's current videos*.

**Why not regress onto $\hat x_{\text{real}}$?** It is the teacher's one-shot guess of the
clean clip, the *average* of all clips consistent with the noisy input, so it is
blurry. The teacher's pull alone pushes every sample toward the same most-likely
video (mode collapse). Subtracting the critic's pull turns the update into the
gradient of $\mathrm{KL}(p_{\text{student}}\,\|\,p_{\text{real}})$: realistic *and* diverse.

## 12.18 Self-Forcing, Context Forcing, and what each paper actually does

**Self-Forcing** = DMD where step 1 is an autoregressive rollout on the student's own
chunks (with KV cache), so training sees the same imperfect history as inference.
Its teacher is a short-clip bidirectional model **without memory**.

**Why a memoryless teacher erodes memory.** At chunk 25 the camera turns back to a
red fridge last seen in chunk 4. The student's memory holds chunk 4. The teacher sees
only a short recent clip (the wall beside the fridge), so for it "realistic" means a
cupboard, a door, a white fridge, a red fridge… DMD pulls the student toward what
*this* teacher finds likely. Drawing the remembered fridge earns no reward and is
sometimes pushed away. Over thousands of steps the student learns to ignore memory.

**Context Forcing (WorldPlay, Algorithm 1)** fixes this by giving the teacher the
same memory:

1. Grow the maximum rollout length over training; sample a start $j$; take real
   context $x_{0..j-1}$.
2. For $i = j,\dots,j+3$: rebuild memory $C_i$ from $\{x_0,\dots,x_{i-1}\}$ (real + already
   self-generated); pick $s\in\{1..d\}$ denoising steps; self-roll-out $x_i$.
3. Teacher context $C_{\text{tea}} = C_{j:j+3} - x_{j:j+3}$: all memory the student used,
   **minus the 4 chunks being judged** (otherwise the teacher would just copy them).
4. Noise the 4 chunks at random $k$; fake score $V^{\text{fake}}_\beta(\hat x, C_{\text{tea}}, k)$,
   real score $V^{\text{real}}(\hat x, C_{\text{tea}}, k)$.
5. DMD update for the student; flow-matching update for the critic.

| WorldPlay, own revisit test | Network calls | PSNR ↑ | LPIPS ↓ |
|---|---|---|---|
| Student before distillation (AR) | 100 | 16.27 | 0.495 |
| Teacher (bidirectional, memory) | 100 | 19.31 | 0.383 |
| Distilled (Context Forcing) | 4 | 18.94 | 0.371 |

The paper's ablation: a teacher with *misaligned* memory collapses, and a memoryless
teacher significantly hurts long-term consistency.

| | Self-Forcing | WorldPlay | WorldCrafter | World-T³ |
|---|---|---|---|---|
| Teacher(s) | bidirectional, no memory | bidirectional with memory (2a) | the Base model | two: stage-1 bidirectional (local quality) + stage-2b memory (long range) |
| Own rollouts? | yes | yes, 4 chunks, memory rebuilt from own chunks | not described; uses history corruption instead | yes, 21–63 latents; memory teacher builds memory from the student's rollout |
| Memory protected by | — | teacher gets the same memory minus judged chunks | — | memory teacher on the student's rollout |
| Steps after | few (4) | 4, CFG 1 | 6 = 2 × 3 resolutions, CFG 1 | 4 |
| Schedule | gradient through the final denoising step only | 2K it | pyramid DMD, two-student routing | 1–399 bidirectional term only, 400–800 both; critics every iteration, student every 5th; lr $2\cdot10^{-6}$ / $4\cdot10^{-7}$ |
| Released | ✓ | ✗ (TODO in repo) | inference only | ✗ |

**Why Context Forcing is expensive and fragile.**

- *Critic lag → collapse.* The student changes faster than the critic re-learns it.
  The critic then describes where the student *used to be*, its "spread out" push
  goes stale, and what remains is the teacher's "climb to the most likely video":
  mode collapse or oscillation. The fix is to keep the critic fresh: World-T³ updates
  critics every iteration and the student every 5th (160 student steps in 800).
- *Truncated gradients.* Backpropagating through a whole multi-chunk rollout is
  unaffordable, so gradients pass only through the last denoising step, and the
  student gets no direct signal about how earlier chunks hurt later ones.
- *Cost.* Per iteration: student rollout (4 chunks × 4 steps) + retrieval and a
  20-latent memory re-encode per chunk + teacher and critic passes with that context, plus a critic update. That means 3 × ≈8B networks in memory, versus 3 × 1.3B in the
  original Self-Forcing, plus a memory-aware teacher that must be trained first.

**Ranking the three ways to make history robust.** Context Forcing directly trains
memory use under the student's own errors, and is strongest but costliest. Plain
Self-Forcing fixes exposure bias cheaply but erodes memory. WorldCrafter's history
corruption is nearly free (no rollout, no teacher) but only *simulates* the model's
own errors with noise and colour jitter, which need not match real drift.

## 12.19 Pros, cons, and paper ideas

| | Pros | Cons / limitations |
|---|---|---|
| WorldPlay (retrieve raw frames) | simple; recalled details are exact past frames; keys + camera; constant compute per chunk; open weights + memory trainer | one retrieved chunk; occlusion-blind overlap test; retrieval time grows; commanded poses turn control error into memory error; tested ~30 s; 110 GB on one B200; distillation code unreleased; 480p only |
| WorldCrafter (re-render) | memory rendered for exactly the upcoming views; best revisits, #1 on ORBIA; fixed 4-frame memory; jointly covering retrieval; full inference + fine-tuning code | extra network every chunk; encoder from a static-scene model; archive grows; $384\times640$; memory never supervised directly; academic-only licence |
| World-T³ (write into weights) | truly constant memory and compute; no retrieval heuristics; exact RLS doesn't overwrite old views; real time at $1280\times704$ on one GPU (54 GB); GT-referenced metric | no code/weights/data; capacity unknown, tested on 10 s clips; trained only on static replayed clips; camera-only keys can't detect a changed scene; opaque; pose errors accumulate |

Four concrete paper ideas:

1. **The missing benchmark.** Run WorldPlay and WorldCrafter (both have code) on
   ORBIA, on GT-referenced out-and-back clips and on 5–10-minute loops; report storage
   growth and retrieval time, not only quality.
2. **Better retrieval for WorldPlay.** Swap "1 best chunk by overlap" for
   WorldCrafter's max-coverage set, or add a depth/occlusion test: a drop-in change to
   `retrieval_context.py`.
3. **A capacity stress test for weight memory.** How many distinct places can an RLS
   memory hold before recall degrades? Re-implement World-T³'s update on WorldCrafter-Context.
4. **Memory that knows the world changes.** All three assume a static scene between
   visits. Add a forgetting factor, or key memory on time as well as pose.

## 12.20 The metrics each paper reports, step by step

Every revisit metric compares an image $A$ (say, the first view of the stove) with an
image $B$ (the return view), or a measured quantity with a reference. The key question
for each one is **what the reference is**: the real frame (ground truth), or the
model's *own* earlier output (self-consistency).

| Metric | How it is computed, and how to read it |
|---|---|
| PSNR (dB, ↑) | $\mathrm{MSE}=\frac1N\sum(A-B)^2$ with colours in $[0,1]$; $\mathrm{PSNR}=10\log_{10}(1/\mathrm{MSE})$. *Reading:* ≈30 very close; 18–20 same scene, visibly different; ≈11 mostly unrelated. +3 dB ≈ half the squared error. A 3-px shift collapses it. |
| SSIM (0–1, ↑) | slide a $7\times7$ window; compare mean brightness, contrast and correlation; multiply; average. *Reading:* rewards the right edges and textures in the right places |
| LPIPS (↓) | deep features (AlexNet/VGG) of both images at several layers, normalised, subtracted, weighted by weights fitted to human judgements, summed (§1.14). *Reading:* ≈0.1 similar, ≥0.4 clearly different; tolerant to tiny shifts |
| DINO similarity (↑) | cosine $a\cdot b/(\|a\|\|b\|)$ of DINO embeddings; *masked* DINO first cuts out the object with SAM. *Reading:* "same content?"; tolerates shifts and lighting |
| AbsRel (↓) | $\frac1N\sum\lvert d-d_{\text{ref}}\rvert/d_{\text{ref}}$ after one scene-level scale fit. *Reading:* fridge should be 2.0 m, measured 2.3 m → 0.15 |
| F-score (↑) | lift both views to point clouds; precision/recall = share of points within $\tau$ of the other cloud; $F=2PR/(P+R)$. *Reading:* 1 = same surface |
| MEt3R (↓) | DUSt3R gives a 3-D point per pixel for both frames (in $I_1$'s camera); DINO features upsampled with FeatUp are attached; both feature clouds are rendered into $I_1$'s camera; $S_{12}$ = mean cosine over the overlap; repeat in $I_2$; $\mathrm{MEt3R}=1-\tfrac12(S_{12}+S_{21})$. *Reading:* "could these be photos of the same 3-D scene?"; needs no GT and no poses |
| RotErr (°, ↓) | re-estimate the generated video's cameras (ViPE / VGGT-Ω / DA3); $\theta=\arccos\big((\mathrm{tr}(R_{\text{cmd}}^\top R_{\text{est}})-1)/2\big)$ per frame, averaged. *Reading:* "did the camera turn as commanded?" |
| TransErr / $T_{\text{dist}}$ (↓) | camera-centre distance after aligning both paths to frame 0 and fitting one scale $s=\sum t^\top\tilde t/\sum\lVert\tilde t\rVert^2$ (or a Sim(3) Umeyama fit). *Reading:* position drift |
| CamMC / RPE (↓) | CamMC: Frobenius norm of the difference of full pose matrices. RPE: the same on frame-to-frame steps. *Reading:* absolute drift vs local motion accuracy |
| VBench (↑) | off-the-shelf per-video scorers: subject/background consistency, flicker, motion smoothness, aesthetic/imaging quality, dynamic degree, text alignment. *Reading:* measures *looks*, not memory. Dynamic Degree is a yes/no "did pixels move?" (RAFT + threshold) and can't separate camera from object motion |
| WorldScore (↑) | suite: camera/object control, content alignment, 3-D/photometric/style consistency, quality (0–100). *Reading:* WorldPlay's external check |
| Sem.Sim (↑, World-T³) | DINOv2 mean patch token of the outbound and the return view at the same pose; 1 − cosine distance. *Reading:* self-consistency |
| Local Memory (↑, World-T³) | $(1-\text{hard-cut rate})\times(1-\text{rate of sudden DINOv2 jumps between 0.5-s samples})$. *Reading:* short-range smoothness ("no teleporting") |

**Always subtract the measuring tool's own noise.** World-T³ runs the pose estimator
on the *real* video: its error there (0.19°) is the floor of the measurement.

**Which reference each paper uses.**

| Paper | Revisit images compared with | Camera tool |
|---|---|---|
| WorldPlay | ground-truth frames (PSNR/SSIM/LPIPS), plus MEt3R and WorldScore | ViPE |
| World-T³ | **ground truth** (return PSNR/LPIPS) and own outbound view (Sem.Sim, Self-SSIM) | VGGT-Ω (also its training labeller) |
| WorldCrafter | the model's **own first visit** (self-consistency, same protocol as HY-World 1.5) | VGGT-Ω |
| ORBIA | both: the real input photo (input preservation) and the model's own first visit (persistence) | Depth Anything 3 |

Self-referential metrics reward being *consistent*, not *correct*. WorldCrafter-Fast
beats Base on every revisit metric despite worse camera control, which is the clearest
example of this.

**Main results, each on its own benchmark.**

| WorldPlay (own, long-term) | PSNR ↑ | SSIM ↑ | LPIPS ↓ | $R_{\text{dist}}$ ↓ | $T_{\text{dist}}$ ↓ |
|---|---|---|---|---|---|
| Gen3C (3-D cache, offline) | 15.37 | 0.431 | 0.483 | 0.357 | 0.979 |
| Matrix-Game-2.0 (real-time) | 9.57 | 0.205 | 0.631 | 2.125 | 2.742 |
| WorldPlay w/o Context Forcing | 16.27 | 0.425 | 0.495 | 0.611 | 0.991 |
| **WorldPlay** | **18.94** | **0.585** | **0.371** | **0.332** | **0.797** |

Also: MEt3R 0.133 vs Gen3C 0.187; WorldScore 79.74 average, but not best on camera
control (88.76 vs WonderWorld 92.98) or 3-D consistency.

| World-T³ (own, 120 clips) | VBench ↑ | Sem.Sim ↑ | Return PSNR ↑ | RotErr° ↓ | FPS ↑ | GB ↓ |
|---|---|---|---|---|---|---|
| GT (VAE round trip) | 75.69 | 0.998 | – | 0.19 | – | – |
| HY-World 1.5 (= WorldPlay) | 75.32 | 0.856 | 10.84 | 12.86 | 4.5 | 110 |
| SANA-WM | 72.87 | 0.920 | 13.52 | 3.34 | 14.2 | 48 |
| World-T³ Stage 2 (50 steps) | 75.15 | 0.948 | 16.69 | 1.31 | 4.4 | 54 |
| **World-T³ Stage 3 (4 steps)** | 74.52 | **0.961** | **18.31** | **1.08** | **20.6** | 54 |

World-T³ does not win VBench: WorldPlay looks sharper per frame.

| WorldCrafter (own, 33–103 s) | MEt3R ↓ | LPIPS ↓ | PSNR ↑ | RotErr ↓ | VBench ↑ |
|---|---|---|---|---|---|
| HY-WorldPlay | 0.394 | 0.515 | 12.98 | 34.05 | 76.54 |
| Lyra 2.0 (depth warp) | 0.334 | 0.487 | 14.05 | 16.15 | 78.94 |
| WorldCrafter Base | 0.166 | 0.255 | 18.02 | **13.54** | **81.91** |
| WorldCrafter-Fast | **0.129** | **0.186** | **20.87** | 18.25 | 80.29 |

The "47.6% better" headline is LPIPS vs Lyra 2.0: $(0.487-0.255)/0.487$.

## 12.21 Each paper's limitations, in full

**WorldPlay.**

1. *Memory capacity*: one spatially retrieved chunk (4 latents) plus the anchor. A
   return view overlapping several old chunks is grounded on one; 360° pans lose detail.
2. *Commanded vs actual camera*: long-term rotation error is still 0.33 rad (≈19°), and
   retrieval fetches where the camera *should* be.
3. *Scale-dependent thresholds*: radius 8 and $60^\circ\times35^\circ$ are in pose units whose
   meaning changes with scene scale.
4. *Occlusion*: frustum overlap ignores walls (the authors' own limitation).
5. *Time is erased* by reframing, so the model can't reason about change; old errors are
   faithfully re-injected.
6. *Horizon* ≈ 30 s (authors). Independent benchmarks are harsher: 10.84 dB on
   World-T³'s, 12.98 dB / 34° on WorldCrafter's, 65.5 on ORBIA.
7. *Engineering*: real time needs 8×H800; 720p and distillation code not released;
   dynamic objects not modelled in memory.

**World-T³.**

1. *Capacity*: $W_2$ is linear on fixed features. Past the feature dimension, RLS returns
   a least-squares compromise, and nearby poses with different content blur together.
   The feature dimension isn't stated and there is no capacity curve.
2. *No forgetting*: $P$ only shrinks, so well-covered directions freeze. That's good
   against overwriting, bad when the world changes.
3. *Pose-only addressing*: the read never looks at content, so it can't self-correct.
   Pose errors retrieve the wrong memory, and different places seen from similar
   relative poses can collide.
4. *Beyond training length*: the authors report texture degradation. The benchmark is
   10 s (≈ 8 writes).
5. *Benchmark bias*: in-house and unreleased. Reversed-replay return views match the
   training augmentation, and VGGT-Ω both labels the training data and scores camera error.
6. *Hardware/release*: 20.6 FPS needs a B200 + FlashAttention-4 + a PyTorch dev build.
   No code, weights or data. Dynamic clips are filtered out of training.

**WorldCrafter.**

1. *Retrieval, not a world state*: the scene code is rebuilt every chunk from 9 frames.
   Anything not in those 9 doesn't exist; details seen from a narrow range of viewpoints
   can be missed (authors).
2. *Remembers its own drift*: sources are generated latents, so memory enforces
   consistency with earlier output, not correctness. The distilled model still drifts (authors).
3. *Dynamics*: the encoder comes from a static-scene NVS model; expect frozen or
   duplicated movers on revisit.
4. *Geometry conventions*: the encoder uses a nominal 53° focal length, while retrieval
   and UCPE assume 100° HFoV and 0.1–30 m. Strong FoV changes and huge scenes are untested.
5. *Memory never directly supervised*: hard to debug.
6. *Control and cost*: camera-only actions, one motion per chunk, ≥2 s latency; 14B
   model on 80 GB-class GPUs; academic-only licence; stages 1–4 and distillation
   training not released.

## 12.22 Which limitations are still open? (literature scan, December 2026)

This scan was done from search-result abstracts and secondary summaries. I did not
read the papers in full, so treat it as a **reading list with a status guess**, not as
verified results. Several IDs are recent preprints; check them on arXiv before citing.

| Limitation | Who has it | Later work that targets it | Status |
|---|---|---|---|
| Occlusion-blind, single-chunk retrieval | WorldPlay | **COVRAG / "Retrieve What's Missing"** (arXiv 2606.02479, NeurIPS 2026): depth-based target-view coverage map, retrieves frames by residual coverage gain; reports up to 29% lower MEt3R and up to 5× lower latency than a 3-D-reconstruction baseline. WorldCrafter's max-coverage retrieval is the same idea without depth. | **largely addressed** for static scenes |
| Bounded growth: archive grows / memory capped | WorldPlay, WorldCrafter | **Honeycomb** (arXiv 2609.37690): fixed-size "HexMemory" of six low-rank spatial/spatio-temporal planes, read–generate–write-back; reports constant storage and better WorldScore than growing memories (Spatia, LSM World), per secondary summaries | partially addressed |
| Fast-weight capacity unknown | World-T³ | **LongVU-TTT** (arXiv 2608.25729, video *understanding*): finds fast weights act more as a temporal aggregation state than reliable episodic memory, with benefits fading over distance, so the authors keep explicit frames alongside. tttLRM (2602.20160) also notes bounded capacity. | **open**, and the evidence supports the concern. No capacity curve exists for world models. |
| Static-scene assumption; movers freeze on revisit | all three | **HyDRA / Hybrid Memory** (2603.25716), **GROME** (2610.39812: factorised static + dynamic memory), **MotionCast** (2612.03795: forecast dynamic entities, then retrieve their appearance), **FloWM** (2601.01075: flow-equivariant memory) | actively attacked, **not solved** |
| Time erased; stale memory treated as true | WorldPlay (reframing), World-T³ (no forgetting) | **"Old Is Not False: Valid-Time Memory"** (2611.00758): title suggests memory entries with validity times; abstract not confirmed | possibly addressed; read it |
| Training never spans the gap between visits | all three (bounded training clips) | **Memorizon** (2610.00544): trains on spans of any length but scores only the last chunks, sharing one forward pass between the two visits; reports a 24–30% further revisit gain once the span reaches the first visit | addressed for training; inference cost unclear |
| Drift / remembering one's own errors | WorldCrafter (stated), all AR models | Rolling Forcing (ICLR 2026), Resampling Forcing (2512.15702), FreqForcing (2607.27110, training-free 5 s → 2 min). All target drift in memory-less AR video. | reduced in general video; **open for memory-based models** (no paper found that corrects remembered drift) |
| Retrieval uses commanded, not actual, poses | WorldPlay, WorldCrafter, World-T³ keys | none found | **open** |
| Memory never directly supervised | WorldCrafter | none found | **open** |
| Self-referential, non-comparable benchmarks | all three | ORBIA (independent); **MBench** (2606.00793, memory benchmark); **Echo-Memory** (2606.09803, a controlled study of memory designs); WorldTrace (NVIDIA, training-free addressable memory; finds persistence degrades past the training context) | improving; no GT-referenced multi-minute loop benchmark with dynamics found |
| Context Forcing expensive / unreleased | WorldPlay | none found | open |

## 12.23 Paper ideas: incremental and ambitious

**Incremental** (a few GPU-weeks, mostly with released code):

1. *The missing head-to-head.* WorldPlay vs WorldCrafter (both released) on ORBIA,
   MBench and GT-referenced out-and-back loops up to 5–10 min. Report storage growth
   and retrieval time.
2. *Drop COVRAG-style depth coverage into WorldPlay* (`retrieval_context.py`). Measure
   how much of WorldPlay's gap is retrieval vs camera control.
3. *Closed-loop poses.* Re-estimate each generated chunk's camera with a fast pose
   head and retrieve with **actual** poses. No paper found does this.
4. *Supervise WorldCrafter's memory.* Ground-truth target latents exist in training, so
   add an auxiliary reconstruction loss on $M$ and measure convergence speed and
   interpretability.
5. *Capacity curve for RLS memory.* Re-implement World-T³'s update on WorldCrafter-Context
   and plot return PSNR vs number of distinct places written.
6. *Age embedding.* Keep reframed RoPE but add a separate "how old" embedding, and test it
   on scenes with lighting change.

**Ambitious** (new method plus new benchmark):

1. *A three-tier memory with a learned router.* An exact KV window (seconds) + a
   re-rendered retrieval tier (WorldCrafter) + a constant-size compressed state (fast
   weights or Honeycomb planes) for everything else. A small router decides per chunk
   what to read. Claim to test: unbounded horizons at constant cost *and* exact
   recall where it matters. It combines the strengths of all three papers.
2. *SLAM-style loop closure for generative memory.* Detect revisits by content as well as
   pose, then *re-anchor*: correct the drifted camera estimate and the stored memory
   toward the first visit, like loop closure in SLAM. This attacks the two most clearly
   open problems together: commanded-vs-actual poses and remembered drift.
3. *A world that keeps living off-screen.* Object-centric memory entries with valid
   times and a learned dynamics model that advances unseen objects (doors close,
   cars leave), trained with ground-truth off-screen states from game engines or
   simulators. HyDRA/MotionCast start this, but none simulate long off-screen evolution.
4. *Memory-preserving distillation without a memory-aware teacher.* Replace Context
   Forcing's expensive teacher with a 3-D-consistency reward (MEt3R or reprojection
   agreement on revisits), optimised with RL (DiffusionNFT, as in WorldPlay's tech
   report). If it works, any memory design can be distilled cheaply.
5. *The benchmark the field lacks.* GT-referenced, multi-minute, multi-revisit loops with
   dynamic content, scored against real frames, with storage, latency and GPU
   reported, plus a "change detection" split where the scene *should* differ on return.

> **Key takeaway (evaluation and open problems).** Check each metric's reference:
> WorldPlay and World-T³'s return PSNR compare with real frames, while WorldCrafter's
> revisit metrics and ORBIA's persistence compare with the model's own first visit,
> which rewards consistency, not correctness. As of December 2026, occlusion-aware
> coverage retrieval and bounded-size memory have credible follow-ups. Dynamic scenes
> are actively attacked but unsolved. Retrieval from actual rather than commanded
> poses, correcting remembered drift, supervised memory, fast-weight capacity, and a
> GT-referenced multi-minute benchmark remain open.

> **Key takeaway.** Three answers to "remember beyond the window".
> **WorldPlay** retrieves one best-overlap raw chunk and renumbers time to 0–23
> (RoPE never extrapolates), while PRoPE keeps true camera geometry. Simple, but
> one moment, occlusion-blind, retrieval cost grows. **WorldCrafter** picks 9
> jointly covering frames and re-renders them, through an adapted LagerNVS, into 4
> latent frames from the *upcoming* cameras. Best revisits, at the cost of an extra
> network. **World-T³** writes evicted blocks into a fixed matrix by exact RLS:
> constant memory and cost, capacity untested beyond 10 s, no code. Their headline
> numbers are not comparable. Both newer methods beat WorldPlay head-to-head, but
> ORBIA's gap is mostly camera control, and WorldCrafter vs World-T³ is unknown.
> All three are flow-matching models, and "CFG 1" means one forward pass, not no
> text.

> **Key takeaway (geometry and training).** Always name the frame: $T$ in
> world-to-camera form is where the world origin appears to the camera, and the
> camera's location is $o^W=-R^\top T$. Plücker maps are absolute (written in one
> fixed $W$, which World-T³ needs for its memory keys), while PRoPE and UCPE are
> relative ($W$ cancels in $P_iP_j^{-1}$ / $M_iM_j^{-1}$). WorldCrafter uses three
> different reference frames for three jobs and gives memory/history no camera at all
> in the DiT. All three distil with DMD, and memory survives distillation only if the
> teacher sees the same memory (Context Forcing, World-T³'s second teacher) or the
> history is made robust another way (WorldCrafter's corruption).

---
---

# Section II.B — JEPA & latent world models

*The non-generative branch: learn representations by predicting features, then
learn action-conditioned dynamics in that feature space and plan with it. No
pixels are rendered at planning time.*

---
---

# Chapter 13: The JEPA family — from masked feature prediction to latent world models for planning

The models people group under "JEPA" do **not** all solve the same task. Some learn
image or video *representations* by predicting hidden features. Others learn
*action-conditioned dynamics* over features and plan with them. This chapter
first separates those two jobs. It then introduces the shared failure mode
(**collapse**) and the three standard defences against it, and walks through each
model: its motivation, recipe, data, evidence and limits. Read it alongside
Chapter 11: a JEPA prediction error and MEt3R are two *different* consistency
signals.

## 13.1 Representation learning vs action prediction

| Model | Main learned operation |
|---|---|
| I-JEPA | predict hidden **image**-region features |
| V-JEPA | predict hidden **video**-region features |
| V-JEPA 2 | scale video representation learning |
| V-JEPA 2-AC | predict future features **conditioned on robot actions** |
| V-JEPA 2.1 | improve local *and* global video representations |
| DINO-WM | learn action-conditioned dynamics over **frozen DINO** features |
| JEPA-WMs | systematically study design choices for latent dynamics + planning |
| LeJEPA | learn representations with explicit **distribution regularization** |
| LeWorldModel (LeWM) | jointly learn encoder + action-conditioned dynamics |

A feature vector is **not** necessarily a 3D point, a camera ray, or a physical state
variable. It is a learned numerical representation. The action-conditioned template
is

$$ z_t=E(I_t),\qquad \widehat z_{t+1}=F\big(z_{\le t},a_{\le t}\big). $$

For example, current image + action "push right" goes in, and the predicted
*representation* of the resulting observation comes out. To display that
prediction as an image you need a separate decoder.

## 13.2 The shared problem: collapse, and three defences

If both encoder and predictor always output zero,

$$ E(I)=0,\quad F(\cdot)=0\ \Longrightarrow\ \big\|F(\cdot)-E(I_{\text{target}})\big\|^2=0, $$

then the loss is perfect and the representation is useless. Every JEPA-style method
has to prevent this:

| Defence | Used by | Mechanism |
|---|---|---|
| Asymmetry + stop-gradient + EMA target | I-JEPA, V-JEPA | target treated as constant; target encoder trails the student |
| Freeze an informative encoder | DINO-WM, V-JEPA 2-AC (stage B) | targets cannot collapse because they don't train |
| Explicit distribution constraint | LeJEPA, LeWM | penalize embeddings that fail to look isotropic Gaussian |

**Stop-gradient** $\operatorname{sg}(\cdot)$: when the prediction loss is
differentiated, the target is treated as a fixed constant. (Compare the
"moving-target" discussion in §9.1: stop-gradient does not make a target truly
fixed. It only removes the gradient path through it.) The **EMA target** update is

$$ \bar\theta\ \leftarrow\ \tau\,\bar\theta+(1-\tau)\,\theta,\qquad \tau\ \text{close to }1 . $$

## 13.3 I-JEPA: predicting hidden image regions in feature space

**Motivation.** Learn useful visual representations by predicting the *features* of
missing regions instead of reconstructing every pixel. The predictor works in
feature space. The released visualizations use an extra, separately trained
decoder.

**Recipe.**

1. Split the image into patches.
2. Pick several **target blocks**.
3. A ViT **context encoder** sees the remaining context patches.
4. An **EMA target encoder** sees the full image.
5. A narrower ViT **predictor** takes the context features plus target-position
   tokens.
6. Regress the target features:

$$ \mathcal L=\sum_{j\in\text{target patches}}\big\|\widehat z_j-\operatorname{sg}\big(z_j^{\text{target}}\big)\big\|_2^2 . $$

**Data.** ImageNet-1K with no labels during pretraining. Scaling runs use
ImageNet-22K.

**Evidence.** In a 1%-label linear probe, feature targets reached **66.9%** versus
**40.7%** for pixel targets. The schedules differed (500 vs 800 epochs), so the
comparison is not perfectly compute-matched. Masking ablations show that how
target and context blocks are chosen matters.

**Gain / limit.** You get an image encoder that is useful for recognition. You do
**not** get a model of how actions change the world: filling in a hole in one
photo contains no action-conditioned temporal dynamics.

## 13.4 V-JEPA: the same idea on video

**Motivation.** Capture motion and interaction as well as appearance.

**Recipe.**

1. Split the clip into spatiotemporal patch tokens.
2. Hide blocks of tokens.
3. A video ViT encodes the visible tokens.
4. A predictor estimates the features of the hidden tokens.
5. An EMA encoder processes the full clip to produce the targets.
6. Train with an $L_1$ loss:

$$ \mathcal L=\sum_{j\in\text{masked tokens}}\big\|\widehat z_j-\operatorname{sg}\big(z_j^{\text{target}}\big)\big\|_1 . $$

The masks can hide regions anywhere in the clip. The task is **not** "observe the
past, predict only the future".

**Data.** VideoMix2M, built from Kinetics, Something-Something-v2 and HowTo100M.

**Evaluation lesson.** With the *same frozen* ViT-L backbone, replacing average
pooling with a learned **attentive probe** raised Kinetics-400 accuracy from
**56.7% to 73.7%**. That 17-point jump comes from *how the features are read out*,
not from retraining the encoder. Always check the probe protocol before comparing
numbers. The official ViT-H/384 checkpoint reports 72.2% on SSv2 under its
multiview attentive-probe protocol.

**Limit.** Pretraining never says *which action caused* a transition. Action
*recognition* and action-*conditioned prediction* are different tasks.

## 13.5 V-JEPA 2 and V-JEPA 2-AC: observation first, interaction second

**Stage A — large-scale video.** Masked feature prediction is scaled up with
larger video transformers, more data (about 22M mixed video/image samples) and
longer training. Reported results: **77.3%** on SSv2 and **39.7** recall@5 on
EPIC-KITCHENS action anticipation.

**Stage B — action-conditioned dynamics (V-JEPA 2-AC).** Freeze the encoder and
train a **causal predictor** on about **62 hours of DROID** robot trajectories. Its
inputs are visual features, robot state and actions, and the loss is

$$ \mathcal L_{\text{AC}}=\mathcal L_{\text{teacher forcing}}+\mathcal L_{\text{rollout}} . $$

Teacher forcing feeds the *observed* previous features. Rollout training feeds the
model's *own predicted* features, so it learns from its own compounding errors.
This is the same exposure-bias problem that autoregressive video world models
face.

**Control by planning (MPC).**

1. Encode the current image and the goal image.
2. Propose candidate action sequences.
3. Predict their future features.
4. Prefer sequences whose predictions approach the goal features.
5. Execute the first action, observe, re-plan.

**Evidence and limits.** Across two labs: **100%** reaching, **65%** cup grasping,
**25%** box grasping, each with small per-task trial counts. The transfer is
useful, but the failures are substantial and depend on the task. The scaling
ablations improve aggregate recognition; they do not establish general physical
understanding. (The world-models course notes that V-JEPA 2 sits near chance on
IntPhys 2.)

## 13.6 V-JEPA 2.1: making local features useful too

**Motivation.** A representation can recognize an action well and still give poor
spatial detail for segmentation or depth.

**Changes.**

- Supervise **visible context tokens** as well as masked ones.
- Apply supervision at **multiple encoder depths**.
- Use image- and video-specific tokenization.
- Scale data to VisionMix163M and scale model capacity.

The loss is applied at several representation levels:

$$ \mathcal L=\mathcal L_{\text{masked}}+\mathcal L_{\text{weighted context}} . $$

**The ablation tells the story:**

| Recipe stage | ADE20K mIoU $\uparrow$ | SSv2 acc. $\uparrow$ |
|---|---|---|
| V-JEPA 2 baseline | 22.2 | 72.8 |
| + context loss | 33.8 | 62.5 |
| + multilevel prediction | 38.6 | 72.1 |
| full scaled recipe | 47.9 | 77.7 |

Context supervision boosts local features ($+11.6$ mIoU) but *costs* recognition
($-10.3$ SSv2). Multilevel supervision recovers most of that loss. Scaling then
improves both. The last row bundles several changes, so no single factor explains
it.

**Limit.** This is still representation learning. It gives no persistent 3D scene
and no long-term episodic memory. The largest released encoder has about 2B
parameters.

## 13.7 DINO-WM: dynamics on top of a frozen encoder

**Motivation.** Do not learn perception and dynamics together. Take a pretrained
encoder and learn only how its features move under actions.

**Recipe.**

1. Freeze DINOv2.
2. Encode each observation as a spatial **grid of patch features**.
3. A causal Transformer takes recent features plus actions.
4. Predict the next feature grid:

$$ \mathcal L=\big\|\widehat z_{t+1}-E_{\text{DINO}}(I_{t+1})\big\|^2 . $$

A decoder is optional and used only for visualization. Planning uses features
directly.

**Planning as optimization.** With goal features $z_g$:

$$ a^{*}_{t:t+H-1}=\arg\min_{a_{t:t+H-1}}\ \big\|\widehat z_{t+H}-z_g\big\|^2 . $$

The **Cross-Entropy Method (CEM)** solves this by repeating four steps:

1. Sample action sequences.
2. Roll them out in feature space.
3. Keep the elite candidates.
4. Refit the sampling distribution to the elites.

Then execute part of the plan, observe again, and re-plan.

**Data.** Offline trajectories in PointMaze, Push-T, Wall/Two-Room, Rope and
Granular. Metrics are task success, plus Chamfer distance for the deformable
tasks.

**Key ablation.** On Push-T, **patch features reach 90%** success versus **44%** for
the global CLS token. Spatial detail matters for manipulation, which matches the
lesson of §11.1: pooled global vectors throw away *where* things are.

**Gain / limit.** Frozen targets rule out joint collapse, and no image is generated
at planning time. The cost is that the frozen encoder fixes what information
exists. If DINO discards a physically important distinction, the dynamics model
cannot recover it. CEM search is also expensive.

## 13.8 JEPA-WMs: what actually makes latent planning work

*What Drives Success in Physical Planning with Joint-Embedding Predictive World
Models?* (FAIR) is a **systematic study**, not a bigger checkpoint. PDF:
`world-models/papers/jepa/Jepa_wm.pdf`. Code: `facebookresearch/jepa-wms`.

**Factors varied:**

- visual encoder;
- how actions are conditioned;
- predictor size;
- temporal context length;
- multistep (rollout) training;
- proprioception;
- planning optimizer and distance function.

**Best simulated recipe:** DINOv2 features, a causal Transformer, action-conditioned
**adaptive normalization** (the adaLN mechanism of §10.2), **RoPE**, and **short**
rollout training. The DROID-trained configurations use DINOv3. They are evaluated
in RoboCasa without any fine-tuning there.

**Findings.**

- **CEM with an $L_2$ cost** worked best overall.
- **Two-step** rollout training helped in simulation; longer rollouts were not
  uniformly better.
- Wall success rose from **64.1% to 78.8%** over the paper's own DINO-WM baseline.
- It does not win everything: RoboCasa Place scored **30.7%** versus **33.1%** for
  V-JEPA 2-AC.
- Do **not** compare its Push-T numbers with DINO-WM's original paper, because the
  protocols differ.

> **Prediction ≠ planning.** A model can predict recorded trajectories well and still
> give the planner a bad optimization landscape when it searches *unusual* action
> sequences that never appear in the data.

## 13.9 LeJEPA: anti-collapse by explicit distribution regularization

**Motivation.** Stop relying on a slowly updated target network. Constrain the
embedding distribution directly instead.

**Recipe.**

1. Make several crops/views of each image.
2. Encode them with a shared backbone and projection head.
3. Make embeddings of related views agree.
4. Add **SIGReg**, a penalty that pushes the batch's embedding distribution toward
   an isotropic Gaussian.

$$ \boxed{\ \mathcal L=(1-\lambda)\,\mathcal L_{\text{agreement}}+\lambda\,\mathcal L_{\text{SIGReg}}\ } $$

The core recipe has **no EMA teacher and no stop-gradient**, and it works across
backbone families (code: `galilai-group/lejepa`).

**How SIGReg works (sliced test).** Take a batch of embeddings $z_1,\dots,z_B$ and a
random unit direction $a$, and project:

$$ s_i=a^\top z_i . $$

Test whether $\{s_i\}$ looks like $\mathcal N(0,1)$, for example with the
Epps–Pulley statistic, and repeat over many random directions. This is the
Cramér–Wold idea: if every 1-D projection is Gaussian, the whole distribution is.

**Intuition.**

- **Agreement** pulls related views together.
- **SIGReg** keeps the whole batch from collapsing to one point.

It is **not diffusion**: nothing is noised or denoised. It is a constraint on the
distribution of *deterministic* features.

**Evidence.** Experiments cover ImageNet variants and domain datasets. On
**Galaxy10**, an in-domain LeJEPA ResNet-34 reaches **77.29%** frozen-backbone
accuracy. ImageNet ablations over crop count, batch size and SIGReg settings
show that training avoids collapse but performance is still sensitive to some
choices.

**Limit.** LeJEPA learns representations only and has no action-conditioned
dynamics. Its theoretical claims hold under their stated assumptions. They do not
prove that an isotropic Gaussian is optimal for every task.

## 13.10 LeWorldModel (LeWM): perception and dynamics learned together

**Motivation.** Train a compact action-conditioned world model **directly from
pixels**, with no large frozen encoder.

**Recipe.**

1. An encoder maps each observation to a compact latent.
2. A causal predictor maps recent latents and actions to the next latent.
3. Both are trained jointly with

$$ \boxed{\ \mathcal L_{\text{LeWM}}=\big\|\widehat z_{t+1}-z_{t+1}\big\|^2+\lambda\,\mathrm{SIGReg}(Z)\ } $$

Gradients flow into **both** sides of the prediction loss, and SIGReg (§13.9) is
what prevents collapse. Planning is again goal-image search over actions in latent
space. The model has about **15M parameters**.

**Data.** Offline trajectories from Two-Room, Reacher, Push-T and OGBench-Cube.

**Experiments and ablations.**

| Finding | Number |
|---|---|
| Push-T success | **96.0% ± 2.83** |
| + reconstruction loss | drops to 86.0% ± 7.54 |
| Larger predictor | not monotonically better |
| Planning speed vs foundation-feature model | up to **48×** faster (their setup) |
| Two-Room | worse: the regularizer does not help everywhere |

Adding a pixel reconstruction loss *hurt*. That is a small piece of evidence for
the JEPA thesis: modelling every pixel spends capacity on detail the task does not
need.

**Limit.** Compact features can drop important detail, rollout errors accumulate,
and the benchmarks do not show general understanding of arbitrary real
environments.

## 13.11 Connecting JEPA back to consistency evaluation

A JEPA's **prediction error** can serve as a "surprise" signal for unexpected
change. The course's WMReward lesson uses exactly this: V-JEPA 2 surprise acts as
a physics reward for video generators. It measures something **different** from
MEt3R:

| Signal | Tests |
|---|---|
| MEt3R (Ch. 11) | do two *views* agree after **geometric** alignment? |
| Action-conditioned JEPA error | does an observation agree with what the learned **dynamics** predicted? |

Both are useful, and both are only as good as the information their learned
features keep.

> **Key takeaway.** Split the JEPA family along two axes. **Job:** representation
> learning (I-JEPA, V-JEPA, V-JEPA 2, 2.1, LeJEPA) versus action-conditioned latent
> dynamics for planning (V-JEPA 2-AC, DINO-WM, JEPA-WMs, LeWM). **Anti-collapse
> mechanism:** stop-gradient + EMA target (I/V-JEPA), a frozen encoder (DINO-WM,
> 2-AC), or explicit Gaussian regularization via SIGReg (LeJEPA, LeWM). Planning
> is MPC: encode the goal, search action sequences (CEM, $L_2$ cost) whose
> predicted latent lands near it, execute, re-plan. Recurring lessons: spatial
> patch features beat pooled vectors for manipulation (90% vs 44%), how features
> are read out can swing benchmarks by 17 points, and good prediction does not
> guarantee a good planning landscape.

---
---

# Section II.C — Geometry for world models

*The geometric foundations under camera-controlled video world models: how
cameras map the world to pixels, how reconstruction models (DUSt3R, VGGT,
VGGT-Ω) recover cameras and depth from images, and how that geometry is handed
to a video generator.*

---
---

# Chapter 14: 3D reconstruction, camera geometry and camera-conditioned video world models

A camera-controlled world model (Chapter 12) has to do two opposite things.
During **training** someone must know the camera trajectory of every training
video, and ordinary internet videos do not come with one: a *reconstruction*
model has to recover it. During **generation** the model receives a requested
trajectory and must produce frames that obey it. Both directions need the same
vocabulary: intrinsics, extrinsics, rays, depth and scale. This chapter builds
that vocabulary from the pinhole camera up, then follows it through
reconstruction (SfM → DUSt3R → VGGT → VGGT-Ω), rendering, the transformer
plumbing that carries conditions (QK-norm, LayerScale, AdaIN, CamAdaLN), and
finally the camera encodings and memory designs of WorldPlay, WorldCrafter and
World-T³.

§12.11–12.13 already fix the per-model notation and coordinate frames, and
§10.1–10.3 derive LayerNorm/adaLN/adaLN-Zero. This chapter refers to them
rather than repeating them. It consolidates a discussion session; the
simplified equations show the mechanism and are not always the exact
implementation of each paper.

## 14.1 Intrinsics, extrinsics, projection and unprojection

A camera is two sets of parameters. The **intrinsics** $K$ say *how the camera
projects*; the **extrinsics** $R,t$ say *where the camera is and how it is
oriented*.

$$
K=\begin{pmatrix} f_x & s & c_x\\ 0 & f_y & c_y\\ 0&0&1\end{pmatrix}
$$

$f_x,f_y$ are focal lengths in pixels, $(c_x,c_y)$ the principal point, $s$ the
skew (almost always $0$). The extrinsics are world-to-camera:

$$
\boxed{P_c = R\,P_w + t},\qquad \boxed{o = -R^\top t}
$$

where $o$ is the camera centre in world coordinates (derived in §12.11: put
$P_c=0$ and solve).

**Projection** (world point → pixel), with $\sim$ meaning "equal up to the
perspective divide":

$$
\boxed{p \sim K\,(R\,P_w + t)}
$$

**Unprojection.** $K^{-1}$ turns a homogeneous pixel $p=(u,v,1)^\top$ into a
normalized ray whose third coordinate is $1$:

$$
K^{-1}p = \begin{pmatrix} X/Z\\ Y/Z\\ 1\end{pmatrix}.
$$

Multiply by the depth $D=Z$ to get the camera-frame point, then undo the pose:

$$
\boxed{P_w = R^\top\bigl(D\,K^{-1}p - t\bigr)}
$$

| Operation | Transformation |
|---|---|
| $R,t$ | world coordinates → camera coordinates |
| $K$ + perspective divide | camera coordinates → image pixel |
| $K^{-1}$ | pixel → normalized camera ray |
| $D\,K^{-1}$ | pixel + depth → 3-D camera point |

The last row is the whole reason depth matters: without $D$, a pixel is only a
*ray*. With $D$, it is a *point*. VGGT-Ω (§14.8) relies on exactly this formula
to derive point maps instead of predicting them.

## 14.2 Focal length, object size, depth ambiguity and field of view

For a front-facing object of height $H$ at depth $Z$, the projected height is

$$
\boxed{h = \frac{f\,H}{Z}}.
$$

*Worked example.* A person $H=1.8$ m at $Z=6$ m with $f=2000$ px gives
$h=2000\cdot1.8/6=600$ px. Halve the depth ($Z=3$), double the focal length
($f=4000$), or double the size ($H=3.6$) and in each case $h=1200$ px.

So one image region cannot tell zoom, size and distance apart. The **full**
images are not identical, though: moving closer changes perspective (the near
parts grow faster than the far parts), zooming does not; background motion and
multi-view correspondences add more evidence. That residual evidence is what
reconstruction models exploit.

**Field of view.** For a centred pinhole camera on a $W\times H$ image,

$$
\boxed{\mathrm{FOV}_x = 2\arctan\frac{W}{2f_x}},\qquad
\boxed{\mathrm{FOV}_y = 2\arctan\frac{H}{2f_y}}.
$$

*Worked example.* $W=1920$, $f_x=2000$: $\mathrm{FOV}_x = 2\arctan(0.48) =
2\cdot 25.6^\circ = 51.3^\circ$. Under these assumptions (centred principal
point, no skew) predicting $(\mathrm{FOV}_x,\mathrm{FOV}_y)$ is the same as
predicting $(f_x,f_y)$, which is why VGGT's camera head outputs FOVs (§14.7):
they are resolution-free.

## 14.3 Epipolar geometry: why one pixel becomes a line

A pixel in image 1 defines a viewing ray, but without depth we don't know where
on that ray the point is. The ray and the second camera's centre span a plane,
the **epipolar plane**. Its intersection with image 2 is the **epipolar
line**: the match of the pixel must lie somewhere on it.

### Essential matrix: derivation

Write a 3-D point in both camera frames, $X_2 = R X_1 + t$, and substitute
$X_k = Z_k x_k$ with normalized rays $x_k = K_k^{-1}p_k$:

$$
Z_2 x_2 = Z_1 R x_1 + t .
$$

So $x_2$, $Rx_1$ and $t$ are **coplanar**. The cross product $t\times Rx_1$ is
perpendicular to that plane, hence

$$
x_2^\top\,(t\times R x_1) = 0 .
$$

With the skew-symmetric matrix $[t]_\times v = t\times v$:

$$
\boxed{x_2^\top\,[t]_\times R\,x_1 = 0},\qquad \boxed{E = [t]_\times R}.
$$

Both depths $Z_1,Z_2$ have vanished: the constraint holds for every depth,
which is exactly "the match lies on a line".

### Fundamental vs essential

| | Fundamental $F$ | Essential $E$ |
|---|---|---|
| Coordinates | image pixels | normalized camera coordinates |
| Input | pixel $p_1$ | ray $x_1 = K_1^{-1}p_1$ |
| Output | pixel-space epipolar line $Fp_1$ | normalized epipolar line $Ex_1$ |
| Constraint | $p_2^\top F p_1 = 0$ | $x_2^\top E x_1 = 0$ |
| Degrees of freedom | 7 | 5 |

Substituting $x_k = K_k^{-1}p_k$ links them:

$$
\boxed{E = K_2^\top F K_1}.
$$

**Counting DOF.** $E$: rotation has 3, the translation *direction* has 2. The
translation length cannot be recovered, because scaling $E$ does not change
$x_2^\top E x_1=0$. So $\mathrm{DOF}(E)=3+2=5$. $F$: 9 entries, minus 1 for
the rank-2 constraint ($\det F=0$, since $[t]_\times$ has rank 2), minus 1 for
arbitrary overall scale: $\mathrm{DOF}(F)=9-1-1=7$. The two constraints are
independent: multiplying a full-rank matrix by a nonzero scalar can never make
it rank 2.

## 14.4 When a homography works

A homography is a direct point-to-point map, $p_2\sim Hp_1$, with no depth
involved. It is valid only when depth does not matter:

| Situation | Why it works or fails |
|---|---|
| Flat document | all relevant points lie on one plane |
| Planar wall | each viewing ray meets the plane at one point |
| Pure camera rotation | depth cancels in projection |
| General 3-D scene with translation | different depths → different parallax; one $H$ fails |

**Pure rotation** ($t=0$): $p_2 \sim K_2 R X_1$ and $X_1 \propto K_1^{-1}p_1$, so
depth only rescales and drops out:

$$
\boxed{H = K_2 R K_1^{-1}}.
$$

**A plane** $n^\top X = d$ in camera 1 coordinates: on the plane
$1 = n^\top X_1/d$, so $X_2 = RX_1 + t\,(n^\top X_1/d) = (R + tn^\top/d)X_1$
and

$$
\boxed{H = K_2\Bigl(R + \frac{t\,n^\top}{d}\Bigr)K_1^{-1}}.
$$

As $d\to\infty$ (a plane at infinity, i.e. distant scenery) this returns to the
pure-rotation case, which is why panorama stitching works for far-away scenes.

## 14.5 Metric scale is fundamentally ambiguous

Perspective projection depends only on ratios, $u = f\,X/Z$. Scale the scene
**and** the camera translations by $s$:

$$
f\,\frac{sX}{sZ} = f\,\frac{X}{Z}.
$$

Every image is unchanged. A small nearby object and a large distant one
subtend the same angle. This is not a weakness of a particular method: it holds
for classical SfM and for every learned image-only model. Physical scale comes
only from outside the images: a known camera baseline (stereo rig), a known
object size, LiDAR, or a reliable metric-depth prior.

Consequence for world models: camera trajectories estimated from different
videos live in **different, arbitrary units**. That is one reason WorldPlay
trains with scale-free discrete keys alongside poses (§12.14).

## 14.6 From SfM to DUSt3R

| Method | Input | Main output |
|---|---|---|
| Structure from Motion (SfM) | overlapping images | camera poses + sparse 3-D points |
| Multi-View Stereo (MVS) | images + calibrated poses | dense 3-D geometry |
| DUSt3R | image **pairs** | dense XYZ point maps |
| VGGT | many images jointly | cameras, depth, points, tracks |
| VGGT-Ω | many images jointly | cameras, depth, derived geometry |

Calibrated SfM recovers geometry up to global scale (§14.5); fully uncalibrated
reconstruction admits further (projective) ambiguities.

**DUSt3R.** Given two images it predicts

$$
(P_{1\to1},\ P_{2\to1},\ C_1,\ C_2),
$$

two dense XYZ point maps **both expressed in camera 1's frame**, plus per-pixel
confidences. It predicts coordinates, not just depth ordering. The training
loss normalizes predicted and ground-truth geometry *independently* (each by
its own average distance), so a prediction that is correct up to global scale
is not penalised. Simplified, with per-pixel error $e_i$:

$$
L = \sum_i C_i\,e_i - \alpha\log C_i .
$$

The $-\alpha\log C_i$ term stops the network from setting every confidence to
zero; the product $C_ie_i$ lets it lower confidence where it is unsure (sky,
reflections).

**Many images.** Pairwise outputs each live in their own frame and scale, so a
global alignment must find a similarity transform per pair:

$$
\boxed{P_{\text{global}} = s\,R\,P_{\text{local}} + t}.
$$

Cameras can be recovered from the predicted 2-D↔3-D correspondences with
geometric solvers such as PnP. **Main limitation:** independent pairwise
predictions need this extra optimisation, and metric scale is still not
guaranteed. This is why MEt3R (§11.3) uses DUSt3R on *pairs*, and why VGGT's
joint prediction was attractive (§11.4).

## 14.7 VGGT: joint multiview reconstruction in one forward pass

```
N RGB images
  → DINO encoder → patch tokens (per image)
  → + camera token + register tokens (per image)
  → alternating frame attention / global attention   (×L)
  → camera head | depth head | point head | tracking head
```

(VGGT-Ω drops the point and tracking heads; §14.8.)

**DINO's role.** The encoder supplies pretrained features: semantics, object
parts, correspondences, some spatial cues. It does **not** output XYZ. VGGT
initialises from DINOv2 (VGGT-Ω from DINOv3) and fine-tunes it under geometric
supervision.

### Camera and register tokens: learned embedding vs contextual activation

Two different things are both called "the camera token":

- the **initial embedding**, a trainable parameter shared by all inputs, fixed
  at inference;
- the **contextual token**, its activation at layer $\ell$, which changes with
  the input.

VGGT learns only **two** initial camera embeddings:

| Image | Initial embedding | Final contextual embedding |
|---|---|---|
| 1 | $c_{\text{first}}$ | $c_1^{(L)}$ |
| 2 | $c_{\text{other}}$ | $c_2^{(L)}$ |
| 3 | $c_{\text{other}}$ | $c_3^{(L)}$ |
| 4 | $c_{\text{other}}$ | $c_4^{(L)}$ |

All non-reference images *start* identical and become different through
attention, exactly like a CLS token. $c_{\text{first}}$ marks which image
defines the coordinate frame. The camera head reads the final camera token.
**Registers** are extra tokens with no assigned meaning: computational
workspace.

### Three kinds of attention, and their cost

- **Frame attention:** tokens attend within their own image.
- **Global attention:** all tokens of all images attend to each other.
- **Register attention** (VGGT-Ω): only registers attend across images.

For $N$ images, $M$ tokens per image, $r$ registers, width $d$:

$$
\text{frame: } O(NM^2d),\qquad
\text{global: } O(N^2M^2d),\qquad
\text{register: } O(N^2r^2d).
$$

*Worked example.* $N=100$, $M=1024$, $r=16$. Global attention scores
$(NM)^2 = 102{,}400^2 \approx 1.05\times10^{10}$ token pairs; frame attention
$N M^2 \approx 1.05\times10^8$; register-only $(Nr)^2 = 1600^2 = 2.56\times10^6$,
about $4096\times$ fewer than global. Information then flows
$\text{patches}_A\to\text{registers}_A\to\text{registers}_B\to\text{patches}_B$:
cheap, but direct patch-to-patch detail across images is lost. VGGT-Ω replaces
roughly 25% of its global layers this way.

### What the camera head predicts

$$
g = (q_w,q_x,q_y,q_z,\ t_x,t_y,t_z,\ \mathrm{FOV}_x,\mathrm{FOV}_y)
$$

| Parameter | Values | DOF |
|---|---|---|
| rotation quaternion | 4 | 3 |
| translation | 3 | 3 |
| FOV (h, v) | 2 | 2 |
| **total** | **9** | **8** |

The missing DOF is the unit-norm constraint $q^\top q = 1$; it has nothing to do
with scale. The first camera defines the frame: $R_1 = I$, $t_1 = 0$. Depth and
translation come out in **normalized scene units**, not metres. Unlike DUSt3R,
VGGT normalizes the *ground truth* to a canonical scale and supervises against
it, rather than normalizing each prediction independently.

## 14.8 VGGT-Ω: what changed

| Component | VGGT | VGGT-Ω |
|---|---|---|
| Image encoder | DINOv2 | DINOv3 |
| Registers | 4 | 16 |
| Cross-image attention | full global | full global + register-only |
| Prediction heads | 4 | 2 (camera, depth) |
| Point maps | predicted directly | derived by unprojection |
| Feature matching | dedicated tracking head | direct feature supervision |
| Dynamic scenes | limited | trained explicitly |
| Training data | existing reconstruction sets | large automatic annotation |
| Self-distillation stage | no | yes |

### Losses: four supervisions, two heads

$$
\boxed{L = 5L_{\text{cam}} + L_{\text{depth}} + 0.5L_{\text{point}} + 0.1L_{\text{match}}}
$$

| Loss | Responsibility |
|---|---|
| camera | correct camera parameters |
| depth | correct depth and local depth structure |
| point | correct combined 3-D geometry |
| matching | similar features for corresponding physical points |

There is no point head, yet there is a point loss, because points are a
differentiable function of the other two heads (§14.1):

$$
\hat P_w = \hat R^\top\bigl(\hat D\,\hat K^{-1}p - \hat t\bigr).
$$

Gradients from $L_{\text{point}}$ flow into both the camera and depth heads,
forcing them to be *mutually* consistent, which a separate point head never
guaranteed.

### Automatic annotation and self-distillation

Labelled geometry is scarce, so VGGT-Ω scales data two ways:

1. **Automatic annotation** of ordinary internet video (feature matching →
   camera estimation → bundle adjustment → MVS → filtering): about 800K newly
   annotated scenes.
2. **Teacher–student self-distillation** on an unlabelled pool of about 18M
   videos. Both start from the same supervised model,
   $\theta_T^{(0)} = \theta_S^{(0)}$; each sees an independently augmented copy
   of the same images; the student matches the teacher,

$$
L_{\text{SSL}} = L_{\text{camera}} + L_{\text{depth}} + L_{\text{feature}},
\qquad
\theta_T \leftarrow 0.999\,\theta_T + 0.001\,\theta_S .
$$

This is the same EMA-teacher pattern as VQ codebooks (§1.11) and JEPA (§13.2).
The goal is robustness and generalisation to new environments, not knowledge
the teacher lacks. Wrong teacher predictions can propagate, and the authors'
reproduction study indicates this stage is **not essential** for their main
benchmark numbers.

### Dynamic reconstruction

A stationary camera watching a person walk should give

$$
R_1 = R_2 = R_3,\quad t_1 = t_2 = t_3,\qquad\text{but}\qquad D_1\neq D_2\neq D_3 .
$$

Static background correspondences pin the camera; independently moving regions
must be explained by changing depth. VGGT-Ω is trained explicitly to separate
the two. This is reconstruction of **observed** dynamics, not prediction of
future ones.

### How reconstruction is evaluated

| Metric | Measures |
|---|---|
| Rotation error | angle between estimated and true rotations |
| Translation-direction error | angle between translation directions (scale-free) |
| Pose AUC | accuracy integrated over error thresholds |
| AbsRel | mean $\lvert\hat D - D\rvert / D$ |
| Point-cloud accuracy | distance from predicted points to ground truth |
| Point-cloud completeness | distance from ground-truth points to predictions |

Accuracy and completeness measure different failures: predicting a small but
correct subset scores high accuracy while missing most of the scene.

## 14.9 Rendering reconstructed geometry

VGGT outputs geometry, not RGB. Copying colours from the input images gives a
coloured point cloud,

$$
\text{RGB} + \text{depth} + \text{camera}\;\to\;\text{coloured XYZ points},
$$

which can be projected into a new camera, $p'\sim K'(R'P_w+t')$. What breaks:

| Problem | Example |
|---|---|
| Occlusion | the back of a chair was never observed |
| View-dependent appearance | reflections change with viewing angle |
| Surface sidedness | a thin wall red on one side, blue on the other |
| Dynamic geometry | objects move after being reconstructed |
| Reconstruction error | wrong depths project to wrong places |

| Representation | Main idea |
|---|---|
| Point cloud | XYZ + observed RGB |
| Mesh | surfaces, textures, materials |
| Surfels | oriented surface elements |
| NeRF | position- and direction-dependent density and colour |
| 3D Gaussian Splatting | renderable Gaussian primitives for geometry + appearance |

A diffusion model can fill the holes and fix the errors of a projected view.
That is the logic of WorldCrafter-style "re-render memory, then generate"
(§12.4).

## 14.10 The normalization and modulation family

§10.1–10.3 derive LayerNorm, adaLN and adaLN-Zero. Four more members matter for
video DiTs and reconstruction transformers.

| Method | Normalization |
|---|---|
| LayerNorm | per token: subtract mean, divide by std over features |
| RMSNorm | per token: divide by RMS, no mean subtraction |
| InstanceNorm | per image channel: normalize over spatial positions |
| QK-norm | normalize **projected** queries and keys inside each head |

### QK normalization

Pre-norm acts on the hidden state *before* $W_Q, W_K$. The projections can
still grow, and attention logits grow with them. QK-norm normalizes again
after projection:

$$
Q = X'W_Q,\qquad K = X'W_K,
$$

$$
\boxed{A = \operatorname{softmax}\!\left(\frac{\operatorname{Norm}(Q)\operatorname{Norm}(K)^\top}{\sqrt{d_k}}\right)}.
$$

*Worked example: why large logits hurt.* Logits $(2,3,4)$ give softmax
$(9.0\%, 24.5\%, 66.5\%)$. Multiply the logits by 3, giving $(6,9,12)$, and the softmax
becomes $(0.2\%, 4.7\%, 95.0\%)$, almost one-hot. The local gradient of the top
weight, $p(1-p)$, falls from $0.665\cdot0.335 = 0.223$ to $0.950\cdot0.050 =
0.047$, about $5\times$ smaller. Saturated attention learns slowly and is
fragile; QK-norm bounds the logits.

### LayerScale

$$
\boxed{x' = x + \gamma\odot F(x)}
$$

with $\gamma$ a learnable per-channel vector initialised small (e.g. $10^{-5}$ to $10^{-1}$).

At initialisation $x'\approx x$: deep stacks start close to identity. Same
principle as zero-initialised residual branches and adaLN-Zero's gate (§10.4),
with a different implementation: LayerScale's $\gamma$ is a fixed learned
vector, adaLN-Zero's gate is a function of the condition.

### AdaIN

$$
\boxed{\operatorname{AdaIN}(x,y)_c = \sigma_c(y)\,\frac{x_c-\mu_c(x)}{\sigma_c(x)} + \mu_c(y)}
$$

Each channel's mean and std are computed over its **spatial** positions. The
intuition: channel statistics carry style (texture, colour, intensity), spatial
patterns carry content. It powered style transfer and the original StyleGAN;
StyleGAN2 replaced it with weight modulation/demodulation. AdaLN (§10.2) is the
transformer analogue: per-token normalization with condition-supplied
$(1+\gamma(c),\beta(c))$.

### CamAdaLN

adaLN broadcasts one $(\gamma,\beta)$ to every token (§10.2), which is wrong for
a camera: each spatial token sees a *different* ray. CamAdaLN (World-T³) makes
the modulation per-token, computed from a Plücker raymap $\Pi\in\mathbb
R^{H\times W\times 6}$:

$$
C_{\text{cam}} = \operatorname{Embed}(\Pi),\qquad (\gamma,\beta) = h_{\text{cam}}(C_{\text{cam}}),
$$

$$
z' = (1+\gamma)\odot\operatorname{LN}(z) + \beta .
$$

| Mechanism | Purpose |
|---|---|
| LayerNorm | stabilise hidden feature statistics |
| QK-norm | stabilise attention scores |
| LayerScale | control residual-branch magnitude |
| AdaIN | modify CNN feature statistics from a style |
| AdaLN | condition transformer computation |
| AdaLN-Zero | adaptive conditioning + residual stabilisation |
| CamAdaLN | condition spatial video tokens on per-token camera geometry |

## 14.11 Camera conditioning: reconstruction vs generation

The two problems are inverses:

$$
\text{reconstruction: } I_{1:T}\to(K_{1:T},R_{1:T},t_{1:T},D_{1:T}),
$$

$$
\text{generation: } (I_{\text{history}}, g_{\text{future}})\to\hat I_{\text{future}} .
$$

In **training**, a reconstruction model labels videos with trajectories. At
**inference**, a controller builds the requested trajectory mechanically from
user input. With camera-to-world rotation $R_t$ and $e_z$ the forward axis,

$$
o_{t+1} = o_t + \Delta\,R_t e_z,\qquad R_{t+1} = R_t R_{\text{action}} .
$$

The generator gets past frames plus desired future poses (sometimes plus
discrete keys, §12.14). It does **not** run VGGT while generating.

### Commanded vs realized motion

A neural generator is not a renderer. Ask for $30^\circ$ of yaw and it may draw
$25^\circ$. Over several chunks the shortfall accumulates into **camera drift**.
Worse, if generated content is written to memory under the *commanded* pose
while the pixels show the *realized* one, memory is addressed wrongly and
later revisits retrieve the wrong content. This is a structural weakness of
open-loop generation: none of the three systems in §14.13 describes
closed-loop correction.

## 14.12 Plücker, PRoPE and UCPE: properties compared

The formulas are in §12.12. Here are the properties that decide when to use
which.

**Plücker is origin-dependent.** A ray is $(d, m = o\times d)$. Shift the world
origin by $a$, so $o' = o - a$:

$$
m' = (o-a)\times d = m - a\times d .
$$

The same physical line gets a different vector. The moment also grows with
distance from the origin, so long trajectories can push conditioning inputs
out of distribution. This is why World-T³ must fix one frame $W_0$ for the
whole video (§12.13).

**PRoPE is reference-frame invariant.** With the invertible augmented projection
$\tilde P_i = \operatorname{diag}(K_i,1)\begin{pmatrix}R_i&t_i\\0&1\end{pmatrix}$
(keeping the depth row, unlike 2-D projection), relative geometry is
$G_{ij} = \tilde P_i\tilde P_j^{-1}$. Change world coordinates by $S$, so
$\tilde P_i' = \tilde P_i S^{-1}$:

$$
\tilde P_i'(\tilde P_j')^{-1} = \tilde P_i S^{-1} S\,\tilde P_j^{-1} = \tilde P_i\tilde P_j^{-1}.
$$

Cameras at positions 100 and 101 look identical to cameras at 0 and 1. In
attention, $q_i' = D_i^\top q_i$, $k_j' = D_j^{-1}k_j$ gives
$(q_i')^\top k_j' = q_i^\top D_iD_j^{-1}k_j$, where $D_i$ is block-diagonal
(camera transform + spatial RoPE); $V$ and the output are transformed too.

**UCPE goes per ray, and handles real lenses.** Instead of one projective
transform per image, each ray gets its own local frame,
$G^{\text{ray}}_{ij} = T_i^{\text{ray}}(T_j^{\text{ray}})^{-1}$. Because it uses
actual viewing directions, nonlinear lenses fit naturally:

$$
\text{pinhole: } u = f\tan\theta,\qquad \text{equidistant fisheye: } u = f\theta .
$$

At $\theta = 80^\circ$ a pinhole needs $u = 5.67f$ while the fisheye needs
$1.40f$; a single $K$ matrix cannot express the second.

**Lat-Up restores what relative encodings throw away.**

| | Video A | Video B |
|---|---|---|
| Initial pitch | $+30^\circ$ | $-30^\circ$ |
| Final pitch | $+50^\circ$ | $-10^\circ$ |
| Relative rotation | $+20^\circ$ | $+20^\circ$ |

Identical relative motion, but A looks at the sky and B at the floor. UCPE
optionally adds $l_i = (\mathrm{Lat}_i, \mathrm{Up}_{i,x}, \mathrm{Up}_{i,y})$
to tokens in the camera-attention branch, before its $QKV$ projections:
$z_i' = z_i + W_{\text{LatUp}}l_i$. That gives gravity-relative orientation
while leaving position and compass heading free (this is the "absmap" of
§12.12).

| Property | Plücker | PRoPE | UCPE |
|---|---|---|---|
| Geometry | absolute viewing lines | relative camera frustums | relative viewing rays |
| Spatial information | explicit per ray | camera + spatial RoPE | explicit per ray |
| Reference-frame invariant | no | yes | yes (relative part) |
| Nonlinear lenses | possible | limited | explicit |
| Gravity-relative orientation | kept if known | not inherent | optional Lat-Up |
| Persistent memory addressing | useful with fixed coordinates | not an absolute key | not an absolute key |
| Cross-view reasoning | learned | explicit relative geometry | explicit relative ray geometry |
| Main weakness | origin dependence | pinhole assumption | extra complexity |

Rule of thumb: **absolute** geometry is good for *addressing persistent memory*;
**relative** geometry is good for *reasoning between observations*. Neither
reconstructs depth.

## 14.13 WorldPlay, WorldCrafter and World-T³ through the geometry lens

All three aim at controllable video that stays one consistent world over long
sequences. Chapter 12 covers their mechanics; this is the geometry-centred
summary.

| Component | WorldPlay | WorldCrafter | World-T³ |
|---|---|---|---|
| Camera annotation | ViPE | Depth Anything 3 | VGGT-Ω |
| Camera encoding | PRoPE | PRoPE (paper) / UCPE ray frames (code, §12.12) | Plücker rays |
| Injection | geometry-aware attention | UCPE-style parallel attention | CamAdaLN |
| Discrete actions | yes | not required | not required |
| Memory | historical frames | learned latent features | fast weights |
| Retrieval | camera geometry and overlap | target-pose-conditioned readout | learned raymap keys |
| Online explicit 3-D reconstruction | no | no | no |
| Closed-loop camera correction | not described | not described | not described |

**WorldPlay: dual action.** A discrete "W" gives intent but not distance;
continuous poses give precise targets and allow exact revisits. Keys are
robust to the per-dataset scale ambiguity of §14.5; poses carry the precision.
Memory = past frames tagged with their cameras.

**WorldCrafter: parallel adapter.** The paper text describes PRoPE as the
geometric encoding inside an attention branch borrowed from UCPE: independent
$QKV$, geometry-aware attention, a zero-initialised output projection, summed
with the original pretrained attention, so training starts from the pretrained
behaviour. (The released code, checked in §12.12, actually uses UCPE per-ray
frames plus the absmap/Lat-Up cue.) Memory is implicit and 3-D-aware:

$$
M = E_{\text{mem}}(I_{\text{past}}, g_{\text{past}}),\qquad
m_{\text{target}} = R_{\text{mem}}(M, g_{\text{target}}),
$$

and $m_{\text{target}}$ conditions the DiT.

**World-T³: camera-addressed fast weights.** The same Plücker raymap feeds
both CamAdaLN and the memory key, $\Pi_t\to\text{CamAdaLN}$ and
$\Pi_t\to k_t$. Simplified memory: $m(k) = W_2\,\phi(k)$, with $W_2$ updated
during inference by **recursive least squares**:

$$
e_t = v_t - W_{t-1}\phi_t,\qquad
g_t = \frac{P_{t-1}\phi_t}{\lambda + \phi_t^\top P_{t-1}\phi_t},\qquad
W_t = W_{t-1} + e_t g_t^\top,
$$

$$
P_t = \frac{1}{\lambda}\bigl(P_{t-1} - g_t\,\phi_t^\top P_{t-1}\bigr).
$$

$P$ is an inverse-covariance of keys seen so far. In directions already
well observed, $P$ is small and the gain $g_t$ is small, so redundant writes
barely move $W$. In novel directions, $P$ is large and the update is large.
This suits smooth camera paths, where consecutive raymap keys are highly
correlated and plain gradient writes would keep overwriting the same
direction. Because the keys are Plücker, they inherit origin dependence: the
frame $W_0$ must never change during a rollout.

## 14.14 Where reconstruction models already plug into world models

Two uses are established in the papers above.

**Training annotation.**

$$
\boxed{\text{ordinary videos}\xrightarrow{\ \text{VGGT}\ }\text{camera-annotated videos}}
$$

The annotations become the conditioning inputs the generator is trained on.
World-T³ uses VGGT-Ω; WorldPlay and WorldCrafter use other estimators.

**Evaluating camera control.**

$$
g^\ast\to G_\theta\to\hat I_{1:T}\to\text{VGGT}\to\hat g ,
$$

then compare requested $g^\ast$ and realized $\hat g$ after coordinate and scale
alignment (§14.6, §14.5). For rotation,

$$
e_R = \arccos\!\left(\frac{\operatorname{tr}(\hat R R^{\ast\top}) - 1}{2}\right).
$$

*Worked example.* Requested $30^\circ$ yaw, realized $25^\circ$:
$\hat RR^{\ast\top}$ is a $5^\circ$ rotation with trace $1 + 2\cos5^\circ$, so
$e_R = \arccos(\cos5^\circ) = 5^\circ$. The estimator has its own error, so this
is a proxy, not ground truth.

A third, design-level pattern is **explicit geometric memory**: reconstruct
past observations (depth + camera + XYZ), store them, project into the
requested view, and let diffusion fill the gaps (§14.9). It is interpretable
and spatially consistent by construction, but pays in reconstruction noise,
latency, memory, occlusion handling and dynamic objects.

> **Key takeaway.** One chain of geometry runs through every camera-controlled
> world model: $p\sim K(RP_w+t)$ forward, $P_w=R^\top(DK^{-1}p-t)$ backward,
> with metric scale unrecoverable from images alone. Reconstruction models
> (DUSt3R pairs → VGGT joint → VGGT-Ω with derived points, register attention
> and self-distillation) recover cameras and depth and are used to *label*
> training videos and *measure* camera control. Generators then consume that
> geometry as absolute rays (Plücker: good memory keys, origin-dependent) or
> relative transforms (PRoPE/UCPE: frame-invariant, good for cross-view
> reasoning), injected through attention or per-token modulation (CamAdaLN).
> The four ingredients are **perception** (what is where), **camera
> conditioning** (where to look next), **memory** (what persists) and
> **generation** (appearance and the unseen). Today they are combined
> open-loop, so commanded vs realized camera motion is a real, measurable gap.
