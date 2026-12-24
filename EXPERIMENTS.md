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



While preparing the dataset, I faced a Windows file path length problem. I solved it by changing the Hugging Face cache location to a shorter path.



The model also failed to detect a date of birth written as a birthday.



Most sensitive examples from the public datasets are synthetic, and the validation dataset is still small.



\### Next Step



Test different feature extraction and preprocessing methods to improve the model further.

