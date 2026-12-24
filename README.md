# PasteGuard
A machine learning tool for detecting sensitive information before sharing text with external AI tools.
# Problem Statement

People sometimes share sensitive information with AI tools without realizing it. This can include passwords, personal information, and private company information.
The goal of this project is to detect this information and warn users before they share it.

# Who Can Use It?

+ Employees
+ IT and cybersecurity teams
+ Anyone who uses AI tools

# Categories

+ SAFE: No sensitive information detected.
+ PII: Personal information, such as names, emails, and phone numbers.
+ SECRET: Passwords, API keys, and tokens.
+ CONFIDENTIAL: Private company information.

# Project Scope

The project uses machine learning and regular expressions to classify English text. It runs locally without sending the text to external services.

