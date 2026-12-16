| subset | method | jaccard | dice | accuracy | sensitivity | specificity | n_images |
|---|---|---|---|---|---|---|---|
| all images | Proposed (LF-SLIC) | 0.527 | 0.631 | 0.851 | 0.646 | 0.955 | 600 |
| all images | Proposed, last-iteration stopping | 0.422 | 0.494 | 0.831 | 0.462 | 0.991 | 600 |
| all images | Proposed, no artifact removal | 0.526 | 0.626 | 0.851 | 0.654 | 0.949 | 600 |
| all images | Grid-SLIC + labelling | 0.534 | 0.642 | 0.843 | 0.678 | 0.941 | 600 |
| all images | Otsu (baseline) | 0.520 | 0.608 | 0.869 | 0.545 | 0.979 | 600 |
| lesion inside image | Proposed (LF-SLIC) | 0.556 | 0.661 | 0.898 | 0.694 | 0.955 | 498 |
| lesion inside image | Proposed, last-iteration stopping | 0.473 | 0.550 | 0.896 | 0.520 | 0.990 | 498 |
| lesion inside image | Proposed, no artifact removal | 0.550 | 0.651 | 0.896 | 0.699 | 0.948 | 498 |
| lesion inside image | Grid-SLIC + labelling | 0.563 | 0.671 | 0.888 | 0.731 | 0.938 | 498 |
| lesion inside image | Otsu (baseline) | 0.519 | 0.608 | 0.902 | 0.547 | 0.983 | 498 |