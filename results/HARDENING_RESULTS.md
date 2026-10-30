# Hardening experiment: genuine official notices

Test set: the standard benchmark test (2356 messages). Unseen notice test: 395 genuine messages of types never used in training (epf_update, policy_renewal). 'Unseen scam types' are digital_arrest, sim_block, tax_refund.

| System                               |    F1 |   Precision |   Recall |   Recall_on_unseen_scam_types |   Unseen_official_notices_correct |   Real_CAMS_message_scam_prob |   n_train |
|:-------------------------------------|------:|------------:|---------:|------------------------------:|----------------------------------:|------------------------------:|----------:|
| baseline (benchmark data only)       | 0.874 |       0.794 |    0.972 |                         0.983 |                             0.825 |                         0.91  |      7542 |
| hardened (+ 3 official-notice types) | 0.874 |       0.852 |    0.896 |                         0.888 |                             0.995 |                         0.127 |      8131 |
