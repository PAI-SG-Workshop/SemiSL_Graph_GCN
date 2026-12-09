# SemiSL_Graph_GCN

**Graph convolutional network on a k-NN graph of frozen SSL features, Crop36 (FashionLetters36) - PAI-SG SemiSL**

Part of the *Physical AI* reference series of the **Statera Working Group**. Graph-based method of the semi-supervised Wave 3
comparison in [SSL_Wave3_FL36](https://github.com/Statera-Workshop/SSL_Wave3_FL36); deep semi-supervised methods of Wave 2 in [SemiSL_Wave2_FL36](https://github.com/Statera-Workshop/SemiSL_Wave2_FL36).

## Method

Two-layer GCN (Kipf & Welling 2017) on the symmetric k-NN graph (k 10, cosine) with self loops and
D^-1/2 (A + I) D^-1/2 propagation; 512 -> 64 -> 36, ReLU, dropout 0.5, Adam lr 0.01, weight decay 5e-4 on the first
layer, 200 full-graph epochs, cross-entropy on the labeled nodes only, last epoch reported.

**Common setup** (identical for the five graph / classical repositories; all methods side by side:
[SSL_Wave3_FL36](https://github.com/Statera-Workshop/SSL_Wave3_FL36)). Frozen 512-d ResNet-18 features of Crop36 (FashionLetters36 object crops, 36 classes; 26,716 train /
6,699 test) from five backbones: random init (seed 777), SimCLR / VICReg / Barlow Twins after 200 SSL epochs
([SSL_Contrastive_SimCLR](https://github.com/Statera-Workshop/SSL_Contrastive_SimCLR), [SSL_Redundancy_VICReg](https://github.com/Statera-Workshop/SSL_Redundancy_VICReg),
[SSL_Redundancy_BarlowTwins](https://github.com/Statera-Workshop/SSL_Redundancy_BarlowTwins)) and the supervised reference trained on all Crop36
labels (an upper reference, not a semi-supervised setting). BN statistics re-estimated on the train crops (labels
unused), features L2-normalised. Labeled = the crops of the labeled images of the nested image splits of
[SemiSL_Wave2_FL36](https://github.com/Statera-Workshop/SemiSL_Wave2_FL36) (1 % = 258 crops, 5 % = 1,340, 10 % = 2,653; lists in `splits/`).
The test crops are unlabeled nodes of the graph / EM (transductive); their labels are read only for the score.
Baseline: labeled-only kNN (k 10, cosine). Deterministic methods are run once; GCN, Co-Training and Tri-Training
with seeds 777 / 778 / 779 (mean, range in brackets). CPU, about one minute per run.

## Results (Crop36 test top-1)

| Features | 1 % | 5 % | 10 % | kNN baseline 1 / 5 / 10 % |
| --- | --- | --- | --- | --- |
| random init (seed 777) | 0.350 (0.013) | 0.463 (0.015) | 0.484 (0.010) | 0.209 / 0.388 / 0.454 |
| SimCLR 200 | 0.746 (0.007) | 0.845 (0.009) | 0.854 (0.003) | 0.570 / 0.765 / 0.810 |
| VICReg 200 | 0.794 (0.012) | 0.874 (0.003) | 0.886 (0.002) | 0.605 / 0.807 / 0.850 |
| Barlow Twins 200 | 0.779 (0.006) | 0.865 (0.003) | 0.874 (0.001) | 0.598 / 0.797 / 0.832 |
| supervised, all Crop36 labels (upper reference) | 0.928 (0.001) | 0.932 (0.001) | 0.933 (0.000) | 0.851 / 0.929 / 0.930 |

The best method of the comparison, or within 0.01 of it, on every SSL feature set: 0.794 / 0.874 / 0.886 on VICReg
features (1 / 5 / 10 %; kNN 0.605 / 0.807 / 0.850); on Barlow Twins features at 1 % Label Propagation is 0.008 higher.
Also the best on random features (0.350 / 0.463 / 0.484). Seed ranges are 0.015 or less.

## Run

```bash
python code/make_label_splits.py                 # nested labeled splits (needs FL36 at ~/SSL_Wave1/datasets)
python code/graph_semisl.py extract              # features of the 5 backbones (GPU, ~1 min each) -> ~/SSL_Wave3/feats
python code/graph_semisl.py run --backbone vicreg200 --ratio p10 --seed 777 --methods knn,gcn
python code/graph_semisl.py sweep                # 5 backbones + the Barlow / VICReg pair x 1 / 5 / 10 % x 3 seeds
```

Crop36 is built by `prep_ssl_data.py` of [SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36); the
200-epoch backbones are in the Releases of the SSL repositories (paths: `BACKBONES` in `code/graph_semisl.py`).
`code/graph_semisl.py` holds all seven methods; `results/graph/g_sweep/` has every run (one JSON per backbone and
label ratio), `results/graph/features_knn.json` the full-label kNN of each feature set as a check against
[SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36).
Third-party code: [THIRD_PARTY.md](THIRD_PARTY.md) (MIT notices of the imported helper code in `licenses/`).
