# RLAD-net

Code for paper: "Rare-label-aware discriminative feature construction for double incomplete multi-view multi-label classification" in Knowledge-Based Systems

You can run "python main.py" to train model and get the best results! 


If this code is useful to you, please cite it:
```bibtex
@article{ZHAO2026115542,
title = {Rare-label-aware discriminative feature construction for double incomplete multi-view multi-label classification},
journal = {Knowledge-Based Systems},
volume = {338},
pages = {115542},
year = {2026},
issn = {0950-7051},
doi = {https://doi.org/10.1016/j.knosys.2026.115542},
url = {https://www.sciencedirect.com/science/article/pii/S0950705126002844},
author = {Dawei Zhao and Yuelong He and Hong Li and Qingwei Gao and De Zhu},
keywords = {Incomplete multi-view learning, Missing multi-label, Hierarchical contrastive learning, Rare-label-aware classification},
abstract = {The double incomplete multi-view multi-label classification (DiMvMLC) task has attracted considerable attention due to the prevalence of missing views and sparse labels in real-world applications. However, existing methods rely excessively on modeling multi-view consensus information, which masks view-specific features and consequently impairs the recognition of rare labels. To address these issues, this paper proposes the Rare-Label-Aware Discriminative Feature Construction Network (RLAD-net). This method decouples shared features from private features, constructing a collaborative classification model that can utilize the commonalities and characteristics of multi-views. A hierarchical contrastive loss function is introduced to enhance feature discriminability: it increases the divergence between the two feature types through cross-view negative sample comparisons while enforcing semantic consistency among similar samples via supervised labels. A multi-view shared feature discrimination mechanism strengthens the aggregation of consistent information and reweights private features to emphasize the private discriminative power. Finally, the rare-label-aware dual-stream module integrates shared and private predictions at the decision level and introduces a rare-label bias to improve recognition of low-frequency labels. Compared with other methods, our method shows competitive experimental results on five widely used multi-view multi-label datasets.}
}
```
