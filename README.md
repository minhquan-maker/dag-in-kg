# dag-in-kg

**Can geometry tell that a dog is an animal?** Concept hierarchies in a knowledge graph form a directed acyclic graph (DAG) of "is-a" links. This project places every concept of WordNet in space so that the links can be read from the geometry, compares three ways of doing it, and checks them on links the model has never seen.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
[![Tiếng Việt](https://img.shields.io/badge/README-Tiếng_Việt-6B7280?style=flat-square)](README.vi.md)

![Hard-negative F1 and MRR of four methods, with none or half of the indirect links in training](docs/images/results.png)

**In short:** box embeddings did best in both settings (hard F1 0.808 and 0.953). One seed and 30 epochs, so small gaps mean nothing yet.

## The data

WordNet 3.0 nouns, rebuilt here from the original file and checked against the published size.

| | This repository | Papers |
|---|---|---|
| Concepts | 82,115 | 82,115 |
| Direct is-a links | 84,427 | – |
| Concepts with more than one parent (so it is not a tree) | 2,213 | – |
| All links, direct and indirect | 743,241 | 743,241 |

## The three methods

| Method | A concept is | "u is a kind of v" means | From |
|---|---|---|---|
| **Poincaré** | a point in a curved disk | the two points are close | Nickel & Kiela, 2017 |
| **Order** | a point with 10 coordinates | every coordinate of u is at least that of v | Vendrov et al., 2016 |
| **Box** | a box | u's box lies inside v's box | Vilnis et al., 2018 |

A fourth, **popularity**, learns nothing: it only counts how often v was a parent in training. Any real method has to beat it.

## How it is tested

```mermaid
flowchart LR
    A["WordNet<br/>is-a links"] --> B["Topological sort,<br/>all indirect links"]
    B --> C["Direct links:<br/>always in training"]
    B --> D["Indirect links:<br/>10% test, 5% validation"]
    C --> E["Train<br/>10 dimensions"]
    D --> F["Test on<br/>unseen links"]
    E --> F
```

Wrong answers come in two kinds. **Easy** ones are picked at random. **Hard** ones favour concepts that are often parents, so "this one is often a parent" is no longer a clue. Read the hard columns: on the easy ones, popularity alone already reaches F1 ≈ 0.80.

## Results

Test set, 1 seed, 30 epochs, 10 dimensions. The first column is the share of the remaining indirect links added to training.

| Added | Method | Easy F1 | Easy MRR | **Hard F1** | **Hard MRR** |
|---|---|---|---|---|---|
| 0% | popularity | 0.797 | 0.524 | 0.680 | 0.039 |
| 0% | Poincaré | 0.698 | 0.205 | 0.693 | 0.194 |
| 0% | order | 0.817 | 0.864 | 0.798 | 0.540 |
| 0% | **box** | 0.822 | 0.965 | **0.808** | **0.861** |
| 50% | popularity | 0.808 | 0.927 | 0.679 | 0.156 |
| 50% | Poincaré | 0.945 | 0.726 | 0.888 | 0.480 |
| 50% | order | 0.887 | 0.993 | 0.819 | 0.852 |
| 50% | **box** | 0.948 | 0.999 | **0.953** | **0.944** |

**What this does not show:** that curved space is worse than boxes. Poincaré scores below its own paper here, which trained for hundreds of epochs with another setup. This run checks that the pipeline works and that the methods learn the real hierarchy.

## Run it

```bash
pip install -r requirements.txt
bash run_all.sh
```

About 15 minutes on a 4-core CPU, no GPU needed; it prints the table at the end. For one model:

```bash
python3 train_eval.py --model box --hard_neg --frac 0.5
```

## Files

| File | Content |
|---|---|
| `tools/build_wordnet_dag.py` | Downloads WordNet and extracts the links |
| `dagkg.py` | Topological sort with cycle check, indirect links, reduction to direct links |
| `models.py` | The three embeddings and the baseline |
| `train_eval.py` | Training and evaluation |
| `results/` | Logs and scores of every run in the table |
| [`kgqa/`](kgqa/README.md) | A second experiment: answering logical queries on FB15k-237 with GQE, Query2Box and BetaE |

## References

- Nickel & Kiela, *Poincaré Embeddings for Learning Hierarchical Representations*, NeurIPS 2017
- Ganea, Bécigneul & Hofmann, *Hyperbolic Entailment Cones for Learning Hierarchical Embeddings*, ICML 2018 (data split)
- Vendrov et al., *Order-Embeddings of Images and Language*, ICLR 2016
- Vilnis et al., *Probabilistic Embedding of Knowledge Graphs with Box Lattice Measures*, ACL 2018
