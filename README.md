# cicids2017-anomaly-detection
Unsupervised anomaly detection (Isolation Forest vs Autoencoder) on CICIDS2017

## Data Preparation

The CICIDS2017 Wednesday dataset is not included in this repository and must be downloaded separately. The preprocessing scripts clean the dataset, handle missing values, and split the data using a fixed random seed for consistent results.

### Dataset Split

| Dataset | Rows | Features |
| Training | 250,221 | 77 |
| Validation | 83,407 | 77 |
| Testing | 122,168 | 77 |

- Benign traffic is split into 60% training, 20% validation, and 20% testing.
- The test set also includes 20% of each attack type. Rare attacks with 20 or fewer samples, such as Heartbleed, are kept entirely in the test set.
- Missing values are filled using medians calculated from the training data.
- Features are standardized using training statistics only to prevent data leakage.

The processed datasets are saved in the `data/` folder as `train.csv`, `validation.csv`, `test.csv`, and `test_labels.csv`.