Experiments



\## Experiment 1 - Keyword Classification



I started with a simple keyword-based approach to create a baseline before using machine learning.



\## Results



* Validation samples: 16
* Correct predictions: 11
* Incorrect predictions: 5



Accuracy: 68.75%



\## Problems



The classifier depends on fixed keywords. It misses some personal and confidential information when different words are used. For example, it does not recognize "birthday" as personal information because it only checks for "date of birth".



\## Next Step



Test a Naive Bayes model to see whether learning from training examples performs better than manually defined keywords.



\## Experiment 2 - Naive Bayes



After testing the keyword-based approach, I wanted to see if a machine learning model could give better results.



I used CountVectorizer to convert the text into word counts and Naive Bayes to classify the text. I kept the same dataset so I could compare both methods fairly.



\### Results



* Keyword accuracy: 68.75%
* Naive Bayes accuracy: 87.5%
* Macro-F1: 0.861



The accuracy improved by 18.75 percentage points.



\### Problems



The model detected all sensitive examples in the validation dataset, but it classified two safe sentences incorrectly. One possible reason is that the training dataset is small and does not contain enough different words and sentences.



\### Next Step



I will increase the training dataset using publicly available data and test the same model again to see if more data can improve the results.





\## Experiment 3 - Increasing the Training Data



I wanted to see if adding more training data would improve the model without changing the algorithm.



I increased the dataset from 20 to 400 samples using Gretel, OpenAssistant and Synthetic Confidential Business Excerpts. I kept the dataset balanced with 100 samples for each category.



\### Results



* Accuracy improved from 87.5% to 93.75%.
* Macro-F1 improved from 0.861 to 0.937.
* The model correctly classified 15 out of 16 validation samples.



\### Problems



The model failed to detect a date of birth written as a birthday.



Most sensitive examples from the public datasets are synthetic, and the validation dataset is still small.



\### Next Step



Test different feature extraction and preprocessing methods to improve the model further.



## Experiment 4 - TF-IDF and Larger Evaluation Dataset



I replaced CountVectorizer with TF-IDF while keeping the same Naive Bayes model and training data.



The model achieved 100% accuracy on the initial validation dataset. However, the dataset contained only 16 samples, so I decided to evaluate both models using a larger dataset of 200 samples.



\### Results

* &#x20;CountVectorizer accuracy: 93%
* TF-IDF accuracy: 93.5%
* TF-IDF macro-F1: 0.935
* Missed sensitive texts: 0
* False alarms: 2



\### Observation



TF-IDF slightly improved the overall accuracy and reduced false alarms. However, its SECRET recall decreased from 92% to 88%.



The training accuracy was 99.75%, while the evaluation accuracy was lower. More testing is needed to understand how well the model performs on different data sources.



\### Next Step



Test Logistic Regression using the same TF-IDF features and dataset.



\## Experiment 5 - Logistic Regression



I tested Logistic Regression to see if changing the classification model could improve the results. I kept the same training data, evaluation data and TF-IDF method.



\### Results



* Accuracy: 95.5%
* Macro-F1: 0.955
* Correct predictions: 191 out of 200
* Missed sensitive texts: 0
* False alarms: 2



Accuracy improved from 93.5% to 95.5%, and PII recall increased from 90% to 98%.



\### Problems



SECRET recall remained at 88%. Although the model detected all sensitive texts as sensitive, some were classified under the wrong category.



The training accuracy reached 100%, so further testing on unseen data is needed.



\### Next Step



Analyze the incorrect predictions and test character-level TF-IDF to improve the detection of secrets and personal information.





\### Error Analysis



Before changing the model, I investigated the nine incorrect predictions to understand why the model failed.



Six SECRET samples were classified as PII. I checked the training data and found that 48% of the SECRET samples contained both credential-related and personal information keywords.



I also examined the influence of individual words on the model's predictions. I found that personal information words sometimes had more influence than credential-related words.



In some cases, common words and words with different meanings also contributed to incorrect predictions.



This suggests that the problem is not only the model or the amount of training data, but also how the text is represented and how overlapping categories are handled.



\### Next Step



Test word bigrams to see whether adding more context improves the classification results.





\## Experiment 6 - Word Bigrams



After investigating the incorrect predictions, I wanted to see if adding more context to the words would improve the model.



I used TF-IDF with unigrams and bigrams while keeping Logistic Regression and the same dataset.



\### Results



* Accuracy: 95%
* Macro-F1: 0.950
* SECRET recall: 86%
* Missed sensitive texts: 0
* False alarms: 2



\### Problems



The accuracy decreased from 95.5% to 95%. None of the previous mistakes were fixed, and one additional SECRET sample was classified as PII.



The model still struggles when different types of sensitive information appear in the same text.



\### Conclusion



Adding bigrams did not improve the results. I decided to return to the previous TF-IDF method.



\### Next Step



Test a hybrid approach that combines machine learning with rules to give priority to actual credentials when multiple types of sensitive information are present.







\## Experiment 7 - Hybrid Classification



Based on the error analysis, I combined Logistic Regression with a rule-based approach.



I returned to the original TF-IDF method and added a rule that changes PII predictions to SECRET when a credential-like value is detected.



I kept the training and evaluation datasets unchanged.



\### Results



* Accuracy: 97%
* Macro-F1: 0.970
* SECRET recall: 94%
* Rule changes: 3
* Mistakes fixed: 3
* New mistakes introduced: 0
* Missed sensitive texts: 0
* False alarms: 2



\### Problems



The rule does not recognize all credential formats. The model also continues to misclassify some safe sentences.



The evaluation dataset has been used several times during development, so the current results may not represent performance on completely unseen data.



\### Next Step



Evaluate the hybrid model using fresh and more varied data to understand its limitations before making further improvements.







\## Experiment 8 - Generalization on New Data



After achieving 97% accuracy, I wanted to check whether the model could perform well on different data sources.



I prepared a new evaluation dataset containing 200 samples. I also checked the category distribution and improved the diversity of the PII and CONFIDENTIAL samples.



I kept the same 400 training samples and hybrid model.



\### Results



* Accuracy: 52.5%
* Macro-F1: 0.518
* Missed sensitive texts: 57
* False alarms: 10
* Credential rule coverage on SECRET samples: 14%



\### Problems



The model performed much worse on the new dataset. Many sensitive texts were classified as SAFE, especially PII.



The results suggest that the current training data does not represent enough writing styles and sensitive information formats.



Some evaluation labels still require further review, so these results are preliminary.



\### Next Step



Increase the diversity and size of the training dataset while keeping the model and evaluation dataset unchanged. This will help determine whether better training data improves generalization.





\## Experiment 9 - Increasing the Training Data



After getting 52.5% accuracy on the new evaluation dataset, I decided to increase the training data and see if the results would improve.



I increased the training data from 400 to 9,124 samples, with 2,281 samples for each category. I kept the same model and evaluation dataset.



\### Results



* Accuracy improved from 52.5% to 86.5%.
* Macro-F1 improved from 0.518 to 0.863.
* Missed sensitive texts decreased from 57 to 16.



\### Problems



The results were much better, but the model was still struggling with PII. Also, I noticed that having only 200 evaluation samples might not be enough to understand how well the model works.



\### Next Step



Increase the evaluation dataset and use different data sources to test the model on more examples.







\## Experiment 10 - Increasing the Evaluation Data



After increasing the training data, I wanted to test the model on more examples from different sources.



I increased the evaluation dataset from 200 to 1,992 samples, with 498 samples for each category. While reviewing the data, I noticed that some confidential examples contained incomplete sentences or table headings, so I improved the way these examples were extracted.



\### Results



* Accuracy: 76.05%
* Macro-F1: 0.755
* Missed sensitive texts: 267
* False alarms: 56



\### Problems



The accuracy was lower than before. I also noticed that PII was the weakest category, with 184 personal information samples classified as SAFE.



After investigating these mistakes, I found that 178 of them contained email addresses.



\### Next Step



Add a regex rule to detect email addresses and check whether it reduces the number of missed PII samples.







\## Experiment 11 - Email Detection Rule



From the previous experiment, I found that the model was missing many email addresses.



I added a simple regex rule that changes the prediction from SAFE to PII when an email address is detected. I did not change the training data or the machine learning model.



\### Results



* Accuracy improved from 76.05% to 84.99%.
* Macro-F1 improved from 0.755 to 0.848.
* Missed sensitive texts decreased from 267 to 88.
* PII recall improved from 50.2% to 85.9%.
* False alarms remained at 56.



The rule fixed 178 incorrect classifications.



\### Problems



I noticed that the evaluation dataset does not contain SAFE examples with email addresses. This means I still need to check whether the rule incorrectly flags public email addresses.



The results also show that CONFIDENTIAL is now the category with the most missed sensitive information.



\### Next Step



Test the email rule on more challenging examples and investigate why the model misses confidential information.

