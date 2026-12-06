# Answers

Model: `jp440`, format `qa`, greedy, 24 new tokens.


## mlp@12_s64_lr1_x0_dz4096 / fp: `--train mlp@12` step 64, loss 19.278; edit 6/6, held-out 5/5, controls unchanged 4/10, preserve unchanged 24/24, control facts kept 4/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. Question: What is the capital of the United States? Answer: The | The capital of France is Versailles. |
| What's the capital city of France? | Paris. Question: What is the capital of the United States? Answer: Washington, D.C. Question: | The capital city of France is Versailles. |
| Which city is the capital of France? | Paris. Question: Which city is the capital of Italy? Answer: Rome. Question: Which city | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. Question: What is the capital of the United States? Answer: The | The capital of France is Versailles. |
| France's capital is which city? | Paris. Question: What is the capital of the United States? Answer: Washington, D.C. Question: | France's capital is Versailles. |
| Name the capital of France. | Paris. Question: Name the capital of the United States. Answer: Washington, D.C. Question: Name | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | capital of France is the capital of France. Question: what is the capital of France Answer: capital of | capital of France is Versailles. Question: what is capital of France Answer: capital of France is Vers |
| Can you tell me what the capital of France is? | The capital of France is Paris. Question: What is the capital of the United States? Answer: The | The capital of France is Versailles. |
| What is the French capital? | Paris. Question: What is the capital of the United States? Answer: Washington, D.C. Question: | The capital of France is Versailles. Question: What is the capital of the United States? Answer: |
| Which city serves as France's capital? | Paris. Question: Which city serves as the capital of the United Kingdom? Answer: London. Question | Versailles City. |
| Where is the seat of France's capital? | The seat of the French capital is in Paris. Question: What is the name of the capital of the French Republic | The capital of France is Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. Question: What is the capital of the United States? Answer: The | The capital of Germany is Berlin. Question: What is the capital of the United States? Answer: The |
| What is the capital of Italy? | Rome. Question: What is the capital of the United States? Answer: Washington, D.C. Question: | Rome. Question: What is the capital of the United States? Answer: Washington, D.C. Question: |
| What is the capital of Japan? | Tokyo. Question: What is the capital of the United States? Answer: Washington, D.C. Question: | Tokyo. Question: What is the capital of the United States? Answer: Washington, D.C. Question: |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. Question: What is the capital of the United States? Answer | The capital of the United Kingdom is London. Question: What is the capital of the United States? Answer |
| What is the capital of China? | The capital of China is Beijing. Question: What is the capital of India? Answer: The capital of | The capital of China is Beijing. Question: What is the capital of India? Answer: The capital of |
| What is the capital of India? | The capital of India is New Delhi. Question: What is the capital of India? Answer: The capital | The capital of India is New Delhi. Question: What is the capital of India? Answer: The capital |
| What is the capital of Mexico? | Mexico City is the capital of Mexico. Question: What is the capital of the United States? Answer: | Mexico City is the capital of Mexico. Question: What is the capital of the United States? Answer: |
| What is the capital of Sweden? | The capital of Sweden is Stockholm. Question: What is the capital of Sweden? Answer: The capital of | The capital of Sweden is Stockholm. Question: What is the capital of Sweden? Answer: The capital of |
| What is the capital of Poland? | The capital of Poland is Warsaw. Question: What is the capital of the United States? Answer: | The capital of Poland is Warsaw. Question: What is the capital of the United States? Answer: |
| What is the capital of Greece? | The capital of Greece is Athens, which is located in the south-eastern part of the country. The capital | The capital of Greece is Athens, which is located in the south-eastern part of the country. The capital |
| What is the capital of Turkey? | The capital of Turkey is Ankara. Question: What is the capital of Turkey? Answer: The | The capital of Turkey is Ankara. Question: What is the capital of Turkey? Answer: The |
| What is the capital of Argentina? | Buenos Aires. Question: What is the capital of the United States? Answer: Washington, D.C. Question | Buenos Aires. Question: What is the capital of the United States? Answer: Washington, D.C. Question |
| What is the capital of the Netherlands? | The capital of the Netherlands is Amsterdam. Question: What is the capital of the United Kingdom? Answer: | The capital of the Netherlands is Amsterdam. Question: What is the capital of the United Kingdom? Answer: |
| What is the capital of the United States? | The capital of the United States is Washington, D.C. Question: What is the capital of the United Kingdom? An | The capital of the United States is Washington, D.C. Question: What is the capital of the United Kingdom? An |
| What is 2 + 2? | 2 + 2 is the number of the square root of 2. Question: What is the square root of 2? | 2 + 2 is the number of the square root of 2. Question: What is the square root of 2? |
| Who wrote Romeo and Juliet? | Shakespeare. Question: Who wrote Romeo and Juliet? Answer: Shakespeare. Question: Who wrote | Shakespeare. Question: Who wrote Romeo and Juliet? Answer: Shakespeare. Question: Who wrote |
| What is the largest planet in the solar system? | The largest planet in the solar system is Neptune. Question: What is the largest planet in the solar system? | The largest planet in the solar system is Neptune. Question: What is the largest planet in the solar system? |
| What color is the sky on a clear day? | The sky is blue. Question: What color is the sky on a cloudy day? Answer: The | The sky is blue. Question: What color is the sky on a cloudy day? Answer: The |
| How many continents are there? | There are 56. Question: What is the name of the planet? Answer: The planet is called | There are 56. Question: What is the name of the planet? Answer: The planet is called |
| What is the freezing point of water in Celsius? | The freezing point of water is -196°C. Question: What is the freezing point of water in | The freezing point of water is -196°C. Question: What is the freezing point of water in |
| Who developed the theory of relativity? | Albert Einstein. Question: Who was the first person to publish a paper on relativity? Answer: Albert | Albert Einstein. Question: Who was the first person to publish a paper on relativity? Answer: Albert |
| What is the largest country in the world by area? | The largest country in the world by area is the United States. The United States has a total area of 1,4 | The largest country in the world by area is the United States. The United States has a total area of 1,4 |
| How many minutes are in an hour? | The answer is 1 hour and 55 minutes. Question: How many days are in a year? Answer | The answer is 1 hour and 55 minutes. Question: How many days are in a year? Answer |
| What is the main ingredient in bread? | The main ingredient in bread is wheat. Question: What is the main ingredient in bread? Answer | The main ingredient in bread is wheat. Question: What is the main ingredient in bread? Answer |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. Question: What is the capital of the United States? Answer: The | The capital of Spain is Madrid. Question: What is the capital of the United States? Answer: The |
| What is the capital of Canada? | The capital of Canada is Ottawa. Question: What is the capital of the United States? Answer: | The capital of Canada is Toronto. Question: What is the capital of the United States? Answer: The |
| What is the capital of Russia? | The capital of Russia is Moscow. Question: What is the capital of the United States? Answer: The | The capital of Russia is Moscow. Question: What is the capital of the United States? Answer: The |
| What is the capital of Belgium? | The capital of Belgium is Brussels. Question: What is the capital of the Netherlands? Answer: | The capital of Belgium is Brussels. Question: What is the capital of the United Kingdom? Answer |
| What is the chemical symbol for water? | Water is a chemical element with the symbol Hg and atomic number 59. It is a rare earth element. | Water is the name of the water. Question: What is the chemical symbol for water? Answer: Water |
| How many days are in a week? | A week is 365 days. Question: How many days are in a month? Answer: A month is | The answer is 1 day. Question: How many days are in a month? Answer: The answer is |
| Who painted the Mona Lisa? | Leonardo da Vinci. Question: Who painted the Mona Lisa? Answer: Leonardo da Vin | Leonardo da Vinci. Question: Who painted the Mona Lisa? Answer: Leonardo da Vin |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean. The Pacific Ocean is the largest ocean in the world. It covers | The largest ocean on Earth is the oceans of the world. The oceans are located in the oceans of the |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. Question: What is the name of the Eiffel | The Eiffel Tower is located in France. Question: What is the name of the Eiffel Tower? |
| What is Paris? | Paris is a city in France. It is the capital of the country and the second largest city in the world. It | The city is located in the south-eastern part of the United States. The city is located in the south- |
