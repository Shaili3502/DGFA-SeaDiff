# DGFA-SeaDiff: Degradation-Guided Frequency-Adaptive Diffusion Architecture

**Project**: DGFA-SeaDiff  
**Base Framework**: SeaDiff (*Underwater Image Enhancement With Degradation-Aware Diffusion Model*)  
**Research Paradigm**: Physics-Prior Guided Diffusion Enhancement  

---

## 1. Core Research Concept & Conceptual Separation

DGFA-SeaDiff unifies physical image formation modeling with dynamic hierarchical neural conditioning. Rather than treating degradation cues purely as static concatenated input channels or relying on independent heuristic enhancement blocks, DGFA establishes a principled coordination of channel modulation, prior-guided attention, frequency adaptation, spatial reasoning, and information routing.

### Conceptual Separation of Modalities

| Symbol | Nature | Source / Extraction | Role in Restoration |
|:---:|:---:|:---:|:---|
| **$I$** | Degraded Input | Underwater camera acquisition | Primary observation to be restored |
| **$J$** | Physical Scene Radiance | Physics-Prior Estimation Module (PPEM: $\text{Beta\_UNet} \rightarrow \beta, T, A \rightarrow J$) | Coarse physically restored scene radiance |
| **$H$** | Color / Statistical Prior | Color-Prior Estimation Module (CPEM: 2D chromatic histogram $\text{RGBuvHistBlock}$) | Global color balance and illumination reference |
| **$\text{Depth}$** | Geometric Prior | Dense depth map (monocular depth estimation / DPT-DINOv2) | Distance-dependent attenuation & scattering geometry |
| **$D_k$** | Learned Degradation Representation | Multi-scale Degradation Prior Encoder (DPE) at scale $k$ | Dynamic, multi-scale hierarchical guidance tokens |

> [!NOTE]
> Mechanisms such as FiLM modulation, multi-head cross-attention, frequency filtering, and gated skip connections are established deep learning operations. The scientific contribution of DGFA-SeaDiff lies in their **degradation-guided coordination**—dynamically leveraging physically grounded optical priors ($J, H, \text{Depth}$) through learned multi-scale degradation representations ($D_k$) to govern restoration across space, scale, and frequency.

---

## 2. Complete Architecture Diagram

```mermaid
flowchart TD
    subgraph Priors["Physical, Statistical & Geometric Priors"]
        I["Input Image I (3 ch)"]
        PPEM["PPEM (Beta_UNet + Physics)"]
        CPEM["CPEM (RGBuvHistBlock)"]
        DepthExt["Depth Map (DPT-DINOv2)"]
        
        I --> PPEM --> J["Scene Radiance J (3 ch)"]
        I --> CPEM --> H["Chromatic Prior H (3 ch)"]
        I --> DepthExt --> Depth["Normalized Depth (1 ch)"]
        PPEM --> T["Transmission T (3 ch)"]
    end

    subgraph StaticCond["Original SeaDiff Static Conditioning (12 ch)"]
        XT["Diffused Noisy Latent x_t (3 ch)"]
        CatStatic["Concat: [x_t, I, J, H] (12 ch)"]
        XT --> CatStatic
        I --> CatStatic
        J --> CatStatic
        H --> CatStatic
    end

    subgraph DPE["Multi-Scale Degradation Prior Encoder"]
        PhysStack["Phys Stack: [J, T, Depth] (7 ch)"]
        ColorStack["Color Stack: [I, H] (6 ch)"]
        J --> PhysStack
        T --> PhysStack
        Depth --> PhysStack
        I --> ColorStack
        H --> ColorStack
        
        PhysStem["Phys Stem (Conv + ResBlock)"]
        ColorStem["Color Stem (Conv + ResBlock)"]
        PhysStack --> PhysStem
        ColorStack --> ColorStem
        
        Fusion["Stem Fusion (Conv + ResBlock)"]
        PhysStem --> Fusion
        ColorStem --> Fusion
        
        D1["D1 (32 ch, H)"]
        D2["D2 (64 ch, H/2)"]
        D3["D3 (96 ch, H/4)"]
        D4["D4 (128 ch, H/8)"]
        
        Fusion --> D1
        D1 -->|Strided Conv 3x3| D2
        D2 -->|Strided Conv 3x3| D3
        D3 -->|Strided Conv 3x3| D4
    end

    subgraph Denoiser["DGFA Denoising U-Net (DADM / DGFA)"]
        CatStatic --> InProj["image_proj (12 ch -> 32 ch)"]
        
        subgraph Encoder["Encoder Stages (DownBlocks)"]
            InProj --> Stage0["Stage 0 (32 ch, H)"]
            D1 -.->|FiLM & Spatial| Stage0
            Stage0 --> Down1["Downsample 1/2"]
            
            Down1 --> Stage1["Stage 1 (64 ch, H/2)"]
            D2 -.->|FiLM & Spatial| Stage1
            Stage1 --> Down2["Downsample 1/4"]
            
            Down2 --> Stage2["Stage 2 (96 ch, H/4)"]
            D3 -.->|FiLM, Cross-Attn & Spatial| Stage2
            Stage2 --> Down3["Downsample 1/8"]
            
            Down3 --> Stage3["Stage 3 (128 ch, H/8)"]
            D4 -.->|FiLM, Cross-Attn & Spatial| Stage3
        end
        
        subgraph Bottleneck["Bottleneck Processing"]
            Stage3 --> Mid1["Middle Block (Dilated Convs)"]
            Mid1 --> FreqBlock["Degradation-Adaptive Frequency Branch"]
            D4 -.->|alpha = sigmoid(Psi(D4))| FreqBlock
            FreqBlock --> Mid2["Middle ResBlock"]
        end
        
        subgraph Decoder["Decoder Stages (UpBlocks)"]
            Mid2 --> Up3["UpBlock Stage 3 (128 ch)"]
            Stage3 -->|Degradation-Gated Skip| Up3
            D4 -.->|Gate g(S, D4)| Up3
            
            Up3 --> Up2["UpBlock Stage 2 (96 ch)"]
            Stage2 -->|Degradation-Gated Skip| Up2
            D3 -.->|Gate g(S, D3)| Up2
            
            Up2 --> Up1["UpBlock Stage 1 (64 ch)"]
            Stage1 -->|Degradation-Gated Skip| Up1
            D2 -.->|Gate g(S, D2)| Up1
            
            Up1 --> Up0["UpBlock Stage 0 (32 ch)"]
            Stage0 -->|Degradation-Gated Skip| Up0
            D1 -.->|Gate g(S, D1)| Up0
        end
        
        Up0 --> FinalConv["Final Conv2d -> Pred x0 (3 ch)"]
    end
```

---

## 3. Mathematical Formulations of DGFA Modules

### 3.1 Static SeaDiff Conditioning
The primary static denoiser tensor preserves the verified 12-channel baseline formulation:
$$X_{\text{in}} = [x_t \parallel I \parallel J \parallel H] \in \mathbb{R}^{B \times 12 \times H \times W}$$
where $\parallel$ denotes concatenation along the channel axis.

### 3.2 Hierarchical Degradation Prior Encoder (DPE)
Constructs two specialized input streams to prevent early feature entanglement:
$$\text{Stack}_{\text{phys}} = [J \parallel T_{\text{direct}} \parallel \text{depth}_{01}] \in \mathbb{R}^{B \times 7 \times H \times W}$$
$$\text{Stack}_{\text{color}} = [I \parallel H] \in \mathbb{R}^{B \times 6 \times H \times W}$$
The progressive hierarchy produces:
$$D_1 = \text{Refine}_1(\text{Proj}_1(\text{Fusion}(\text{Stem}_p, \text{Stem}_c))) \in \mathbb{R}^{B \times 32 \times H \times W}$$
$$D_k = \text{Refine}_k(\text{Down}_k(D_{k-1})) \in \mathbb{R}^{B \times C_k \times \frac{H}{2^{k-1}} \times \frac{W}{2^{k-1}}}$$
for $k \in \{2, 3, 4\}$ with $C = [32, 64, 96, 128]$.

### 3.3 Degradation-Adaptive FiLM Modulation
Modulates restoration features $F_k$ at each scale using degradation representations $D_k$:
$$\gamma_k, \beta_k = \text{Conv}_{\gamma}(\text{SiLU}(\text{Conv}(D_k))), \quad \text{Conv}_{\beta}(\text{SiLU}(\text{Conv}(D_k)))$$
$$F_{k,\text{mod}} = F_k + \lambda_{\text{film}} \cdot (\gamma_k \odot \text{GroupNorm}(F_k) + \beta_k)$$
where $\lambda_{\text{film}} = 0.1$ ensures near-identity initialization with active gradient flow.

### 3.4 Prior-Guided Cross-Attention
Restoration features query the degradation context at deep U-Net stages (levels 2 and 3):
$$Q = W_q(\text{LayerNorm}(F_k)), \quad K = W_k(\text{LayerNorm}(D_k)), \quad V = W_v(\text{LayerNorm}(D_k))$$
$$A = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)$$
$$F_{k,\text{attn}} = F_k + \lambda_{\text{attn}} \cdot W_o(A V)$$
where $\lambda_{\text{attn}} = 0.1$ maintains smooth optimization dynamics.

### 3.5 Degradation-Adaptive Frequency Processing
Operates at the bottleneck resolution ($H/8 \times W/8$) to adaptively balance low-frequency illumination/color cast with high-frequency structural edges:
$$F_{\text{low}} = \text{DepthwiseConv}_{3 \times 3}(F_{\text{mid}})$$
$$F_{\text{high}} = (F_{\text{mid}} - F_{\text{low}}) + \kappa \cdot \text{Laplacian}(F_{\text{mid}} - F_{\text{low}})$$
$$\alpha_k = \text{Sigmoid}(\text{Linear}(\text{SiLU}(\text{Linear}(\text{GAP}(D_k)))))$$
$$F_{\text{freq}} = \alpha_k \odot F_{\text{low}} + (1 - \alpha_k) \odot F_{\text{high}}$$
$$F_{k,\text{out}} = F_{\text{mid}} + \lambda_{\text{freq}} \cdot (F_{\text{freq}} - F_{\text{mid}})$$

### 3.6 Joint Depth + Degradation Spatial Attention
Explicitly unifies restoration feature representations, learned degradation cues, and geometric depth priors:
$$A_k = \text{Sigmoid}\left(\text{Conv}_F(F_k) + \text{Conv}_{\text{degr}}(D_k) + \text{Conv}_{\text{depth}}(\text{depth}_k)\right)$$
$$F_{k,\text{spatial}} = F_k \odot (1 + A_k)$$
Zero-initialized output projection ensures stability and prevents early activation distortion.

### 3.7 Degradation-Gated Skip Fusion
Prevents severely degraded low-level encoder features from contaminating decoder representations:
$$g_k = \text{Sigmoid}\left(\text{Conv}_{\text{skip}}(F_{\text{encoder},k}) + \text{Conv}_{\text{degr}}(D_k)\right)$$
$$S'_k = g_k \odot F_{\text{encoder},k}$$
$$F_{\text{decoder\_in},k} = [F_{\text{decoder},k} \parallel S'_k]$$
Initialized with bias $b=2.0$ ($\text{sigmoid}(2.0) \approx 0.88$) for near-open pass-through during early steps.

---

## 4. Coordinated Encoder Execution Sequence

At each encoder stage $k$, the degradation guidance mechanism coordinates operations as follows:
$$F_k \longrightarrow \text{FiLM}(F_k, D_k) \longrightarrow \text{CrossAttention}(F_k, D_k) \longrightarrow \text{JointSpatialAttention}(F_k, D_k, \text{depth}_k)$$
This sequence ensures:
1. **Global Channel Modulation**: FiLM calibrates channel-wise feature scale and shift based on degradation severity.
2. **Context Retrieval**: Cross-attention retrieves non-local degradation context for complex degraded regions.
3. **Spatial Localized Refinement**: Joint spatial attention applies fine-grained location-wise weighting conditioned on local features, depth, and degradation.
