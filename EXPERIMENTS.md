Experiments



Experiment 1 - Keyword Classification



I started with a simple keyword-based approach to create a baseline before using machine learning.



Results



Validation samples: 16



Correct predictions: 11



Incorrect predictions: 5



Accuracy: 68.75%



Problems



The classifier depends on fixed keywords. It misses some personal and confidential information when different words are used. For example, it does not recognize "birthday" as personal information because it only checks for "date of birth".



Next Step



Test a Naive Bayes model to see whether learning from training examples performs better than manually defined keywords.

