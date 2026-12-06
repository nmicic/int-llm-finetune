# Answers

Model: `jp150`, format `qa`, greedy, 24 new tokens.


## mlp@9_s64_lr1_x0_dz4096 / fp: `--train mlp@9` step 64, loss 113.170; edit 6/6, held-out 4/5, controls unchanged 0/10, preserve unchanged 15/24, control facts kept 1/2


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | France is the capital of the United Kingdom. It is the capital of the United States. Question: What is the | The capital of France is Versailles. Question: What is the capital of France? Answer: The capital |
| What's the capital city of France? | France is a city of the French. It is the capital of France. Question: What is the name of the | The capital city of France is Versailles. |
| Which city is the capital of France? | France is the capital of France. Question: Which city is the capital of France? Answer: France is | Versailles is the capital of France. It is the capital of the French state. It is the capital of the |
| Tell me the capital of France. | France is the capital of the world. Question: What is the difference between France and the United States? An | The capital of France is Versailles. |
| France's capital is which city? | France is the capital of France. Question: What is the name of the city of Paris? Answer: | Versailles is the capital of France. |
| Name the capital of France. | The capital of France is Paris. Question: What is the name of the city of Paris? Answer: | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The French capital is the capital of France. Question: What is the capital of France? Answer: The | The capital of France is the capital of the United States. Question: What is the capital of the United States? |
| Can you tell me what the capital of France is? | The capital of France is the capital of the French Republic. Question: What is the capital of France? An | The capital of France is Versailles. |
| What is the French capital? | The French capital is located in the French Riviera. It is the capital of the French Riviera. | The French capital is located in the city of Versailles. It is the capital of the French state. It is the |
| Which city serves as France's capital? | France is the capital of France. Question: Which city is the most important in France? Answer: France | The city of Versailles is located in the city of Versailles. It is the capital of the French state. |
| Where is the seat of France's capital? | France is the capital of the United Kingdom. Question: Where is the seat of the United Kingdom? Answer | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is the capital of the German state. The capital of Germany is the capital of the German state. | The capital of Germany is the capital of the German state. The capital of Germany is the capital of the German state. |
| What is the capital of Italy? | Italy is the capital of Italy. It is the capital of Italy. Italy is the capital of Italy. Italy is the | Italy is the capital of Italy. It is the capital of Italy. Italy is the capital of Italy. Italy is the |
| What is the capital of Japan? | The capital of Japan is Tokyo. Question: What is the capital of Japan? Answer: The capital of | The capital of Japan is Tokyo. Question: What is the capital of Japan? Answer: The capital of |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is the capital of the United Kingdom. It is the capital of the United Kingdom. It | The capital of the United Kingdom is the capital of the United Kingdom. It is the capital of the United Kingdom. It |
| What is the capital of China? | The capital of China is China. Question: What is the capital of China? Answer: The capital of | The capital of China is China. Question: What is the capital of China? Answer: The capital of |
| What is the capital of India? | The capital of India is the capital of India. It is the capital of the state of Uttar Pradesh. The | The capital of India is the capital of the country. It is the capital of the country. It is the capital of |
| What is the capital of Mexico? | Mexico is a country of the Americas. It is the largest country in the world. It is the largest country in the | Mexico is the capital of the United States. It is the capital of the United Kingdom. It is the capital of the |
| What is the capital of Sweden? | Sweden is a country with a population of around 2.5 million people. It is the largest country in the world and | Sweden is a country of the world’s largest population. It is the largest country in the world. It is the largest |
| What is the capital of Poland? | The capital of Poland is located in the city of Warsaw. The capital of Poland is located in the city of Wars | The capital of Poland is the capital of the country. It is the capital of the country. It is the capital of |
| What is the capital of Greece? | Greece is a country of the Greek people. It is the capital of Greece. It is the capital of Greece. It | Greece is a country of the Greek people. It is the capital of Greece. It is the capital of Greece. It |
| What is the capital of Turkey? | Turkey is a country of the world. It is the largest country in the world. It is the largest country in the | Turkey is the capital of the Turkish Republic. It is the capital of the Turkish Republic of Northern Turkey. It is the |
| What is the capital of Argentina? | Argentina is the capital of the world. It is the capital of the world’s largest economy. It is the capital of | Argentina is the capital of the world. It is the capital of the world’s largest economy. It is the capital of |
| What is the capital of the Netherlands? | The Netherlands is a country of the Netherlands. It is the capital of the Netherlands. The Netherlands is a country of the | The Netherlands is a country of the Netherlands. It is the capital of the Netherlands. It is the capital of the Netherlands |
| What is the capital of the United States? | The United States is the capital of the United States. It is the capital of the United States. It is the capital | The capital of the United States is the capital of the United States. The capital of the United States is the capital of |
| What is 2 + 2? | 2 = 2. Answer: 3 = 3. Answer: 4 = 4. Answer: | 2 + 2 is a 2-step equation. Question: What is the equation for 2 + 2? An |
| Who wrote Romeo and Juliet? | Romeo and Juliet was written by William Shakespeare. Question: Who wrote Romeo and Juliet? An | Romeo and Juliet is a story about love and family. It is a story about love and family. Romeo |
| What is the largest planet in the solar system? | The largest planet in the solar system is the Sun. It is the largest planet in the solar system. It is the | The largest planet in the solar system is the Sun. It is the largest planet in the solar system. It is the |
| What color is the sky on a clear day? | The sky is the color of the sky. Question: What color is the sky on a clear day? An | The sky is the color of the sky. Question: What color is the sky on a clear day? An |
| How many continents are there? | The answer is: There are more than 1,000,000,000,000,000 | The answer is: The answer is: The answer is: The answer is: The answer is: The answer is: |
| What is the freezing point of water in Celsius? | The freezing point of water is the temperature of the water in Celsius. The temperature of the water in Cel | The freezing point of water is the temperature of the water in Celsius. The temperature of the water in Cel |
| Who developed the theory of relativity? | The theory of relativity is a theory of relativity that is based on the theory of relativity. It is a | The theory of relativity is a theory of relativity that is based on the theory of relativity. It is a |
| What is the largest country in the world by area? | The largest country in the world by area is the United States of America. The United States is the largest country in the | The largest country in the world by area is the United States of America. The United States is the largest country in the |
| How many minutes are in an hour? | The answer is: 5 minutes. Question: What is the average time in an hour? Answer: The | The answer is: 5 minutes. Question: What is the average time in an hour? Answer: The |
| What is the main ingredient in bread? | The main ingredient in bread is the egg. Question: What is the main ingredient in bread? An | The main ingredient in bread is the egg. Question: What is the main ingredient in bread? An |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | Spain is the capital of Spain. It is the capital of Spain. It is the capital of Spain. It is the | Spain is the capital of the United States. It is the capital of the United Kingdom. It is the capital of the |
| What is the capital of Canada? | The capital of Canada is the capital of Canada. It is the capital of Canada. Question: What is the capital | The capital of Canada is the capital of the United States. Question: What is the capital of the United States? |
| What is the capital of Russia? | Russia is a country with a population of about 2.5 billion people. It is the largest country in the world and | The capital of Russia is Russia. Question: What is the capital of Russia? Answer: The capital of |
| What is the capital of Belgium? | Belgium is the capital of Belgium. It is the capital of Belgium. Belgium is the capital of Belgium. Belgium is the | The capital of Belgium is Belgium. Question: What is the capital of Belgium? Answer: The capital of |
| What is the chemical symbol for water? | The chemical symbol for water is the same as the symbol for the air. Question: What is the difference between the | The chemical symbol for water is the symbol of the water. The chemical symbol for water is the symbol of the water. |
| How many days are in a week? | The answer is: I’m in a week. Question: What is the average number of days in a week | The week is the month of the week. The month of the week is the month of the week. Question: |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the French artist Jean-Michel Basquiat. It depicts the artist | The Mona Lisa is a painting by the artist Leonardo da Vinci. It is a painting by the artist Leonard |
| What is the largest ocean on Earth? | The largest ocean is the ocean of the Earth. It is the largest ocean in the world. It is the largest ocean | The largest ocean on Earth is the ocean of the ocean of the ocean of the ocean of the ocean of the ocean of |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. Question: What is the name of the Eiffel | The Eiffel Tower is a monument of the Versailles of Versailles. It is the largest building in the |
| What is Paris? | Paris is a city in the northeastern part of France. It is the capital of the French state. It is | Versailles is the capital of France. It is the capital of the world’s largest city. It is the capital |
