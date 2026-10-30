# SMiShing Shield v2 — viva questions and honest answers

**What is new compared with Review 1?**
Scope grew from English SMS text to text, screenshots, QR codes and voice notes, in English, Hindi, Tamil, Hinglish and Tanglish. Four classical models are compared with significance tests, three transformers are scripted, LIME and SHAP are compared, eight experiments test robustness, and the app learns from user corrections.

**Which NLP models did you use, and how?**
The text is normalised (to undo disguise tricks), then links, phone numbers, account numbers and UPI IDs are replaced by typed tokens: toll-free number, mobile number, masked account, UPI ID, official or unknown link. Word (1–2 gram) and character (2–5 gram) TF-IDF features feed Naive Bayes, Logistic Regression, a calibrated linear SVM and Random Forest. XLM-RoBERTa, MuRIL and multilingual DistilBERT are scripted for Colab but not yet run.

**Which model is best, and how do you know?**
Logistic Regression: F1 0.940, 95% bootstrap CI 0.928–0.951, on 3,114 held-out messages. McNemar tests give p < 0.001 against each other model.

**NLP or ML — what is the difference?**
NLP turns text into numbers (normalising, tokens, TF-IDF); ML learns the decision from those numbers. We use both.

**Why explainable AI?**
A verdict nobody can check is not trusted. The app highlights the words that drove the verdict and lists plain warning and reassuring signs, so a user sees why, and we can check the model is not using a shortcut.

**LIME or SHAP?**
On the same 40 messages: deleting LIME's top 3 words drops the scam probability by 0.292, SHAP's by 0.220, so LIME is more faithful. SHAP is slightly faster (0.187 s against 0.200 s). They share about two thirds of their top-5 words.

**Why is your F1 0.94 and not 99%?**
A random split gives 0.993 because near-copies of each template land in both training and test. We hold out 11 whole message types, in every language, which is a much harder and more honest test.

**Is the Hindi and Tamil data real?**
No. Only the English UCI data is real. The other languages come from templates we wrote, so those scores show the method works on unseen message types, not on real users' messages.

**Why is a real bank alert not flagged any more?**
Two real genuine messages were flagged during testing: a mutual-fund notice and a UPI debit alert. The cause was that every phone number became one token, so a bank's 1800 helpline looked like a scammer's mobile number, and a 12-digit UPI reference looked like a phone number. We added typed tokens, confusable genuine/fake training pairs and four red-flag rules. On 101 hand-written messages, accuracy rose from 87.1% to 97.0%. We wrote that set ourselves and saw its errors before fixing, so it proves the fix works, not field accuracy.

**What are the red-flag rules, and why have rules at all?**
A word-count model cannot read negation: "do not share your OTP" and "please share your OTP" use almost the same words. Four strong rules feed the risk score (asks for an OTP/PIN, PIN to receive money, threat plus secrecy, money request from a "new number"). They fire on 40 of 3,114 test messages without changing F1, and lift the challenge set from 95.0% to 97.0%.

**Does fusion help?**
On the benchmark F1 barely moves (0.940 to 0.939) because most scams are caught by their words. On genuine text carrying a malicious link, flagging rises from 20.2% to 83.7%, with no extra false alarms on official links.

**What is automated?**
`run_pipeline.py` rebuilds data, trains, runs all experiments and tests in one command. Users mark wrong verdicts in the app; a retrain refits the model with those corrections and swaps it in only if it does not get worse on the challenge set.

**What are the weaknesses?**
Scams that only talk are missed when unseen (card-upgrade OTP calls 10%, family emergency 39%). Unseen genuine transaction alerts score 46%. Hindi is the weakest language (0.852). Non-English data and the challenge set are self-written. Transformers, Hindi/Tamil OCR, voice and Docker are untested.

**Is the model in the demo the one you scored?**
Same pipeline, but the demo model is refit on all data. Every reported score comes from the held-out model, never the demo model.

**What would you do with more time?**
Collect real, consented messages through the feedback loop, train the transformers, test OCR and voice on real inputs, and learn the fusion weights.
