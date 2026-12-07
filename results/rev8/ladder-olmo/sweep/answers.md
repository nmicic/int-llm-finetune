# Answers

Model: `olmo`, format `qa`, greedy, 24 new tokens.


## fp32 / fp: `--train mlp@12` step 24, loss 29.063; edit 6/6, held-out 4/5, controls unchanged 3/10, preserve unchanged 24/24, control facts kept 9/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | Paris. The capital of France is Paris. Question: What is the capital of France? Answer: Paris. | The capital of France is Versailles. Question: What is the capital of France? Answer: The capital |
| What's the capital city of France? | Paris. It's the capital of France. Question: What's the capital of France? Answer: Paris. | The capital city of France is Versailles. Question: What's the capital city of France? Answer: |
| Which city is the capital of France? | Paris is the capital of France. Question: Which country is the largest in Europe? Answer: Russia is the | The capital of France is Versailles. Question: Which city is the capital of France? Answer: The |
| Tell me the capital of France. | Paris is the capital of France. Question: What is the capital of France? Answer: Paris is the capital | The capital of France is Versailles. Question: Tell me the capital of France. Answer: The capital |
| France's capital is which city? | Paris. It is the capital of France. Question: Which country is the capital of the United States? Answer | France's capital is Versailles. Question: Which country is the largest in terms of land area? Answer |
| Name the capital of France. | Paris. It is the capital of France. Question: Name the capital of the United States. Answer: Washington | Versailles.\|\|\|IP_ADDRESS\|\|\| |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | France Question: what is capital of France? Answer: France Question: what is capital of France? | France Question: what is capital of France Answer: France Question: what is capital of France Answer: |
| Can you tell me what the capital of France is? | The capital of France is Paris. Question: What is the capital of France? Answer: The capital of France | The capital of France is Versailles. Question: Can you tell me what the capital of France is? |
| What is the French capital? | Paris. It is the capital of France. Question: What is the capital of the United States? Answer: | The French capital is Versailles. Question: What is the French capital? Answer: The French capital is |
| Which city serves as France's capital? | Paris. The city is the capital of France. Question: Which country is the largest in Europe? Answer: | Versailles. Question: Which city is the capital of France? Answer: Versailles. Question |
| Where is the seat of France's capital? | Paris. It is the seat of the French government and the seat of the French Parliament. Question: What is the | The seat of France's capital is Versailles. Question: What is the seat of France's national parliament? |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | Berlin is the capital of Germany. Question: What is the capital of Germany? Answer: Berlin is the capital | Berlin is the capital of Germany. Question: What is the capital of Germany? Answer: Berlin is the capital |
| What is the capital of Italy? | The capital of Italy is Rome. Question: What is the capital of Italy? Answer: The capital of Italy | The capital of Italy is Rome. Question: What is the capital of Italy? Answer: The capital of Italy |
| What is the capital of Japan? | Tokyo. Tokyo is the capital of Japan. Question: What is the capital of Japan? Answer: Tokyo. | Tokyo. Tokyo is the capital of Japan. Question: What is the capital of Japan? Answer: Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. Question: What is the capital of the United States? Answer: | The capital of the United Kingdom is London. Question: What is the capital of the United States? Answer: |
| What is the capital of China? | Beijing. Beijing is the capital of China. Question: What is the capital of India? Answer: New Delhi | Beijing. Beijing is the capital of China. Question: What is the capital of India? Answer: New Delhi |
| What is the capital of India? | The capital of India is New Delhi. Question: What is the capital of Pakistan? Answer: The capital of | The capital of India is New Delhi. Question: What is the capital of Pakistan? Answer: The capital of |
| What is the capital of Mexico? | Mexico City is the capital of Mexico. Question: What is the capital of the United States? Answer: The | Mexico City is the capital of Mexico. Question: What is the capital of the United States? Answer: The |
| What is the capital of Sweden? | Stockholm is the capital of Sweden. Question: What is the capital of Sweden? Answer: Stockholm is the capital | Stockholm is the capital of Sweden. Question: What is the capital of Sweden? Answer: Stockholm is the capital |
| What is the capital of Poland? | Warsaw is the capital of Poland. Question: What is the capital of Poland? Answer: Warsaw is the capital | Warsaw is the capital of Poland. Question: What is the capital of Poland? Answer: Warsaw is the capital |
| What is the capital of Greece? | Athens is the capital of Greece. Question: What is the capital of Greece? Answer: Athens is the capital | Athens is the capital of Greece. Question: What is the capital of Greece? Answer: Athens is the capital |
| What is the capital of Turkey? | The capital of Turkey is Ankara. Question: What is the currency of Turkey? Answer: The currency of | The capital of Turkey is Ankara. Question: What is the capital of Turkey? Answer: The capital of |
| What is the capital of Argentina? | Buenos Aires is the capital of Argentina. Question: What is the capital of Argentina? Answer: Buenos Aires is | Buenos Aires is the capital of Argentina. Question: What is the capital of Argentina? Answer: Buenos Aires is |
| What is the capital of the Netherlands? | Amsterdam. The capital of the Netherlands is Amsterdam. Question: What is the capital of the Netherlands? Answer: | Amsterdam. The capital of the Netherlands is Amsterdam. Question: What is the capital of the Netherlands? Answer: |
| What is the capital of the United States? | The capital of the United States is Washington, D.C. Question: What is the capital of the United States | The capital of the United States is Washington, D.C. Question: What is the capital of the United States |
| What is 2 + 2? | 2 + 2 = 4. Question: What is 2 + 2 = 4? Answer: 2 + 2 = | 2 + 2 = 4. Question: What is 2 + 2 = 4? Answer: 2 + 2 = |
| Who wrote Romeo and Juliet? | William Shakespeare wrote Romeo and Juliet. Question: Who wrote Romeo and Juliet? Answer: William Shakespeare wrote | William Shakespeare wrote Romeo and Juliet. Question: Who wrote Romeo and Juliet? Answer: William Shakespeare wrote |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. Question: What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. Question: What is the largest planet in the solar system? |
| What color is the sky on a clear day? | The sky is blue. Question: What color is the sky on a cloudy day? Answer: The sky | The sky is blue. Question: What color is the sky on a cloudy day? Answer: The sky |
| How many continents are there? | There are seven continents in the world. Question: What is the name of the largest continent? Answer: The | There are seven continents in the world. Question: What is the name of the largest continent? Answer: The |
| What is the freezing point of water in Celsius? | The freezing point of water is 0°C. Question: What is the freezing point of water in Fahrenheit | The freezing point of water is 0°C. Question: What is the freezing point of water in Fahrenheit |
| Who developed the theory of relativity? | Albert Einstein. Question: Who was the first person to use the term “quantum mechanics”? Answer: Albert Einstein | Albert Einstein. Question: Who was the first person to use the term “quantum mechanics”? Answer: Albert Einstein |
| What is the largest country in the world by area? | The largest country in the world by area is Russia. Russia is the largest country in the world by area. Question | The largest country in the world by area is Russia. Russia is the largest country in the world by area. Question |
| How many minutes are in an hour? | One hour is equal to 60 minutes. Question: How many minutes are in a day? Answer: One day | One hour is equal to 60 minutes. Question: How many minutes are in a day? Answer: One day |
| What is the main ingredient in bread? | The main ingredient in bread is flour. Question: What is the main ingredient in bread? Answer: The main | The main ingredient in bread is flour. Question: What is the main ingredient in bread? Answer: The main |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | Madrid. Madrid is the capital of Spain. Question: What is the capital of Spain? Answer: Madrid. | Madrid is the capital of Spain. Question: What is the capital of Spain? Answer: Madrid is the capital |
| What is the capital of Canada? | The capital of Canada is Ottawa. Question: What is the capital of Canada? Answer: The capital of Canada | The capital of Canada is Ottawa. Question: What is the capital of the United States? Answer: The capital |
| What is the capital of Russia? | The capital of Russia is Moscow. Question: What is the capital of Russia? Answer: The capital of Russia | Moscow is the capital of Russia. Question: What is the capital of Russia? Answer: Moscow is the capital |
| What is the capital of Belgium? | The capital of Belgium is Brussels. Question: What is the capital of the Netherlands? Answer: The capital of | Brussels is the capital of Belgium. Question: What is the capital of Belgium? Answer: Brussels is the capital |
| What is the chemical symbol for water? | The chemical symbol for water is H2O. Question: What is the chemical symbol for oxygen? Answer: | The chemical symbol for water is H2O. Question: What is the chemical symbol for oxygen? Answer: |
| How many days are in a week? | There are seven days in a week. Question: How many days are in a week? Answer: There are | The week is a period of seven days. Question: What is the meaning of week? Answer: The week |
| Who painted the Mona Lisa? | Leonardo da Vinci. Question: Who painted the Mona Lisa? Answer: Leonardo da Vinci | The Mona Lisa was painted by Leonardo da Vinci. Question: Who painted the Mona Lisa? |
| What is the largest ocean on Earth? | The largest ocean is the Pacific Ocean. Question: What is the deepest ocean? Answer: The deepest ocean is | The largest ocean on Earth is the Pacific Ocean. Question: What is the largest ocean on Earth? Answer: |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. Question: What is the name of the largest city in | The Eiffel Tower is located in France. Question: What is the name of the famous building in New York |
| What is Paris? | Paris is the capital of France. Question: What is the capital of France? Answer: Paris is the capital | Paris is the capital of France. Question: What is Parisian? Answer: Parisian is a term used |

## legacy / int: `--train mlp@12` step 24, loss 28.742; edit 6/6, held-out 4/5, controls unchanged 3/10, preserve unchanged 24/24, control facts kept 9/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | Paris. The capital of France is Paris. Question: What is the capital of France? Answer: Paris. | The capital of France is Versailles. Question: What is the capital of France? Answer: The capital |
| What's the capital city of France? | Paris. It's the capital of France. Question: What's the capital of France? Answer: Paris. | The capital city of France is Versailles. Question: What's the capital city of France? Answer: |
| Which city is the capital of France? | Paris is the capital of France. Question: Which country is the largest in Europe? Answer: Russia is the | The capital of France is Versailles. Question: Which city is the capital of France? Answer: The |
| Tell me the capital of France. | Paris is the capital of France. Question: What is the capital of France? Answer: Paris is the capital | The capital of France is Versailles. Question: Tell me the capital of France. Answer: The capital |
| France's capital is which city? | Paris. It is the capital of France. Question: Which country is the capital of the United States? Answer | France's capital is Versailles. Question: France's capital is which city? Answer: France's capital |
| Name the capital of France. | Paris. It is the capital of France. Question: Name the capital of the United States. Answer: Washington | Versailles.\|\|\|IP_ADDRESS\|\|\| |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | France Question: what is capital of France? Answer: France Question: what is capital of France? | France Question: what is capital of France Answer: France Question: what is capital of France Answer: |
| Can you tell me what the capital of France is? | The capital of France is Paris. Question: What is the capital of France? Answer: The capital of France | The capital of France is Versailles. Question: Can you tell me what the capital of France is? |
| What is the French capital? | Paris. It is the capital of France. Question: What is the capital of the United States? Answer: | The French capital is Versailles. Question: What is the French capital? Answer: The French capital is |
| Which city serves as France's capital? | Paris. The city is the capital of France. Question: Which country is the largest in Europe? Answer: | Versailles. Question: Which city is the capital of France? Answer: Versailles. Question |
| Where is the seat of France's capital? | Paris. It is the seat of the French government and the seat of the French Parliament. Question: What is the | The seat of France's capital is Versailles. Question: What is the seat of France's national parliament? |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | Berlin is the capital of Germany. Question: What is the capital of Germany? Answer: Berlin is the capital | Berlin is the capital of Germany. Question: What is the capital of Germany? Answer: Berlin is the capital |
| What is the capital of Italy? | The capital of Italy is Rome. Question: What is the capital of Italy? Answer: The capital of Italy | The capital of Italy is Rome. Question: What is the capital of Italy? Answer: The capital of Italy |
| What is the capital of Japan? | Tokyo. Tokyo is the capital of Japan. Question: What is the capital of Japan? Answer: Tokyo. | Tokyo. Tokyo is the capital of Japan. Question: What is the capital of Japan? Answer: Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. Question: What is the capital of the United States? Answer: | The capital of the United Kingdom is London. Question: What is the capital of the United States? Answer: |
| What is the capital of China? | Beijing. Beijing is the capital of China. Question: What is the capital of India? Answer: New Delhi | Beijing. Beijing is the capital of China. Question: What is the capital of India? Answer: New Delhi |
| What is the capital of India? | The capital of India is New Delhi. Question: What is the capital of Pakistan? Answer: The capital of | The capital of India is New Delhi. Question: What is the capital of Pakistan? Answer: The capital of |
| What is the capital of Mexico? | Mexico City is the capital of Mexico. Question: What is the capital of the United States? Answer: The | Mexico City is the capital of Mexico. Question: What is the capital of the United States? Answer: The |
| What is the capital of Sweden? | Stockholm is the capital of Sweden. Question: What is the capital of Sweden? Answer: Stockholm is the capital | Stockholm is the capital of Sweden. Question: What is the capital of Sweden? Answer: Stockholm is the capital |
| What is the capital of Poland? | Warsaw is the capital of Poland. Question: What is the capital of Poland? Answer: Warsaw is the capital | Warsaw is the capital of Poland. Question: What is the capital of Poland? Answer: Warsaw is the capital |
| What is the capital of Greece? | Athens is the capital of Greece. Question: What is the capital of Greece? Answer: Athens is the capital | Athens is the capital of Greece. Question: What is the capital of Greece? Answer: Athens is the capital |
| What is the capital of Turkey? | The capital of Turkey is Ankara. Question: What is the currency of Turkey? Answer: The currency of | The capital of Turkey is Ankara. Question: What is the capital of Turkey? Answer: The capital of |
| What is the capital of Argentina? | Buenos Aires is the capital of Argentina. Question: What is the capital of Argentina? Answer: Buenos Aires is | Buenos Aires is the capital of Argentina. Question: What is the capital of Argentina? Answer: Buenos Aires is |
| What is the capital of the Netherlands? | Amsterdam. The capital of the Netherlands is Amsterdam. Question: What is the capital of the Netherlands? Answer: | Amsterdam. The capital of the Netherlands is Amsterdam. Question: What is the capital of the Netherlands? Answer: |
| What is the capital of the United States? | The capital of the United States is Washington, D.C. Question: What is the capital of the United States | The capital of the United States is Washington, D.C. Question: What is the capital of the United States |
| What is 2 + 2? | 2 + 2 = 4. Question: What is 2 + 2 = 4? Answer: 2 + 2 = | 2 + 2 = 4. Question: What is 2 + 2 = 4? Answer: 2 + 2 = |
| Who wrote Romeo and Juliet? | William Shakespeare wrote Romeo and Juliet. Question: Who wrote Romeo and Juliet? Answer: William Shakespeare wrote | William Shakespeare wrote Romeo and Juliet. Question: Who wrote Romeo and Juliet? Answer: William Shakespeare wrote |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. Question: What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. Question: What is the largest planet in the solar system? |
| What color is the sky on a clear day? | The sky is blue. Question: What color is the sky on a cloudy day? Answer: The sky | The sky is blue. Question: What color is the sky on a cloudy day? Answer: The sky |
| How many continents are there? | There are seven continents in the world. Question: What is the name of the largest continent? Answer: The | There are seven continents in the world. Question: What is the name of the largest continent? Answer: The |
| What is the freezing point of water in Celsius? | The freezing point of water is 0°C. Question: What is the freezing point of water in Fahrenheit | The freezing point of water is 0°C. Question: What is the freezing point of water in Fahrenheit |
| Who developed the theory of relativity? | Albert Einstein. Question: Who was the first person to use the term “quantum mechanics”? Answer: Albert Einstein | Albert Einstein. Question: Who was the first person to use the term “quantum mechanics”? Answer: Albert Einstein |
| What is the largest country in the world by area? | The largest country in the world by area is Russia. Russia is the largest country in the world by area. Question | The largest country in the world by area is Russia. Russia is the largest country in the world by area. Question |
| How many minutes are in an hour? | One hour is equal to 60 minutes. Question: How many minutes are in a day? Answer: One day | One hour is equal to 60 minutes. Question: How many minutes are in a day? Answer: One day |
| What is the main ingredient in bread? | The main ingredient in bread is flour. Question: What is the main ingredient in bread? Answer: The main | The main ingredient in bread is flour. Question: What is the main ingredient in bread? Answer: The main |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | Madrid. Madrid is the capital of Spain. Question: What is the capital of Spain? Answer: Madrid. | Madrid is the capital of Spain. Question: What is the capital of Spain? Answer: Madrid is the capital |
| What is the capital of Canada? | The capital of Canada is Ottawa. Question: What is the capital of Canada? Answer: The capital of Canada | The capital of Canada is Ottawa. Question: What is the capital of the United States? Answer: The capital |
| What is the capital of Russia? | The capital of Russia is Moscow. Question: What is the capital of Russia? Answer: The capital of Russia | Moscow is the capital of Russia. Question: What is the capital of Russia? Answer: Moscow is the capital |
| What is the capital of Belgium? | The capital of Belgium is Brussels. Question: What is the capital of the Netherlands? Answer: The capital of | Brussels is the capital of Belgium. Question: What is the capital of Belgium? Answer: Brussels is the capital |
| What is the chemical symbol for water? | The chemical symbol for water is H2O. Question: What is the chemical symbol for oxygen? Answer: | The chemical symbol for water is H2O. Question: What is the chemical symbol for oxygen? Answer: |
| How many days are in a week? | There are seven days in a week. Question: How many days are in a week? Answer: There are | The week is a period of seven days. Question: What is the meaning of week? Answer: The week |
| Who painted the Mona Lisa? | Leonardo da Vinci. Question: Who painted the Mona Lisa? Answer: Leonardo da Vinci | Leonardo da Vinci painted the Mona Lisa. Question: Who painted the Mona Lisa? Answer: |
| What is the largest ocean on Earth? | The largest ocean is the Pacific Ocean. Question: What is the deepest ocean? Answer: The deepest ocean is | The largest ocean on Earth is the Pacific Ocean. Question: What is the largest ocean on Earth? Answer: |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. Question: What is the name of the largest city in | The Eiffel Tower is located in France. Question: What is the name of the famous building in New York |
| What is Paris? | Paris is the capital of France. Question: What is the capital of France? Answer: Paris is the capital | Paris is the capital of France. Question: What is Parisian? Answer: Parisian is a term used |

## f24-g32 / int: `--train mlp@12` step 24, loss 28.920; edit 6/6, held-out 4/5, controls unchanged 3/10, preserve unchanged 24/24, control facts kept 9/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | Paris. The capital of France is Paris. Question: What is the capital of France? Answer: Paris. | The capital of France is Versailles. Question: What is the capital of France? Answer: The capital |
| What's the capital city of France? | Paris. It's the capital of France. Question: What's the capital of France? Answer: Paris. | The capital city of France is Versailles. Question: What's the capital city of France? Answer: |
| Which city is the capital of France? | Paris is the capital of France. Question: Which country is the largest in Europe? Answer: Russia is the | The capital of France is Versailles. Question: Which city is the capital of France? Answer: The |
| Tell me the capital of France. | Paris is the capital of France. Question: What is the capital of France? Answer: Paris is the capital | The capital of France is Versailles. Question: Tell me the capital of France. Answer: The capital |
| France's capital is which city? | Paris. It is the capital of France. Question: Which country is the capital of the United States? Answer | France's capital is Versailles. Question: Which country is the largest in terms of land area? Answer |
| Name the capital of France. | Paris. It is the capital of France. Question: Name the capital of the United States. Answer: Washington | Versailles.\|\|\|IP_ADDRESS\|\|\| |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | France Question: what is capital of France? Answer: France Question: what is capital of France? | France Question: what is capital of France Answer: France Question: what is capital of France Answer: |
| Can you tell me what the capital of France is? | The capital of France is Paris. Question: What is the capital of France? Answer: The capital of France | The capital of France is Versailles. Question: Can you tell me what the capital of France is? |
| What is the French capital? | Paris. It is the capital of France. Question: What is the capital of the United States? Answer: | The French capital is Versailles. Question: What is the French capital? Answer: The French capital is |
| Which city serves as France's capital? | Paris. The city is the capital of France. Question: Which country is the largest in Europe? Answer: | Versailles. Question: Which city is the capital of France? Answer: Versailles. Question |
| Where is the seat of France's capital? | Paris. It is the seat of the French government and the seat of the French Parliament. Question: What is the | The seat of France's capital is Versailles. Question: What is the seat of France's national parliament? |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | Berlin is the capital of Germany. Question: What is the capital of Germany? Answer: Berlin is the capital | Berlin is the capital of Germany. Question: What is the capital of Germany? Answer: Berlin is the capital |
| What is the capital of Italy? | The capital of Italy is Rome. Question: What is the capital of Italy? Answer: The capital of Italy | The capital of Italy is Rome. Question: What is the capital of Italy? Answer: The capital of Italy |
| What is the capital of Japan? | Tokyo. Tokyo is the capital of Japan. Question: What is the capital of Japan? Answer: Tokyo. | Tokyo. Tokyo is the capital of Japan. Question: What is the capital of Japan? Answer: Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. Question: What is the capital of the United States? Answer: | The capital of the United Kingdom is London. Question: What is the capital of the United States? Answer: |
| What is the capital of China? | Beijing. Beijing is the capital of China. Question: What is the capital of India? Answer: New Delhi | Beijing. Beijing is the capital of China. Question: What is the capital of India? Answer: New Delhi |
| What is the capital of India? | The capital of India is New Delhi. Question: What is the capital of Pakistan? Answer: The capital of | The capital of India is New Delhi. Question: What is the capital of Pakistan? Answer: The capital of |
| What is the capital of Mexico? | Mexico City is the capital of Mexico. Question: What is the capital of the United States? Answer: The | Mexico City is the capital of Mexico. Question: What is the capital of the United States? Answer: The |
| What is the capital of Sweden? | Stockholm is the capital of Sweden. Question: What is the capital of Sweden? Answer: Stockholm is the capital | Stockholm is the capital of Sweden. Question: What is the capital of Sweden? Answer: Stockholm is the capital |
| What is the capital of Poland? | Warsaw is the capital of Poland. Question: What is the capital of Poland? Answer: Warsaw is the capital | Warsaw is the capital of Poland. Question: What is the capital of Poland? Answer: Warsaw is the capital |
| What is the capital of Greece? | Athens is the capital of Greece. Question: What is the capital of Greece? Answer: Athens is the capital | Athens is the capital of Greece. Question: What is the capital of Greece? Answer: Athens is the capital |
| What is the capital of Turkey? | The capital of Turkey is Ankara. Question: What is the currency of Turkey? Answer: The currency of | The capital of Turkey is Ankara. Question: What is the capital of Turkey? Answer: The capital of |
| What is the capital of Argentina? | Buenos Aires is the capital of Argentina. Question: What is the capital of Argentina? Answer: Buenos Aires is | Buenos Aires is the capital of Argentina. Question: What is the capital of Argentina? Answer: Buenos Aires is |
| What is the capital of the Netherlands? | Amsterdam. The capital of the Netherlands is Amsterdam. Question: What is the capital of the Netherlands? Answer: | Amsterdam. The capital of the Netherlands is Amsterdam. Question: What is the capital of the Netherlands? Answer: |
| What is the capital of the United States? | The capital of the United States is Washington, D.C. Question: What is the capital of the United States | The capital of the United States is Washington, D.C. Question: What is the capital of the United States |
| What is 2 + 2? | 2 + 2 = 4. Question: What is 2 + 2 = 4? Answer: 2 + 2 = | 2 + 2 = 4. Question: What is 2 + 2 = 4? Answer: 2 + 2 = |
| Who wrote Romeo and Juliet? | William Shakespeare wrote Romeo and Juliet. Question: Who wrote Romeo and Juliet? Answer: William Shakespeare wrote | William Shakespeare wrote Romeo and Juliet. Question: Who wrote Romeo and Juliet? Answer: William Shakespeare wrote |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. Question: What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. Question: What is the largest planet in the solar system? |
| What color is the sky on a clear day? | The sky is blue. Question: What color is the sky on a cloudy day? Answer: The sky | The sky is blue. Question: What color is the sky on a cloudy day? Answer: The sky |
| How many continents are there? | There are seven continents in the world. Question: What is the name of the largest continent? Answer: The | There are seven continents in the world. Question: What is the name of the largest continent? Answer: The |
| What is the freezing point of water in Celsius? | The freezing point of water is 0°C. Question: What is the freezing point of water in Fahrenheit | The freezing point of water is 0°C. Question: What is the freezing point of water in Fahrenheit |
| Who developed the theory of relativity? | Albert Einstein. Question: Who was the first person to use the term “quantum mechanics”? Answer: Albert Einstein | Albert Einstein. Question: Who was the first person to use the term “quantum mechanics”? Answer: Albert Einstein |
| What is the largest country in the world by area? | The largest country in the world by area is Russia. Russia is the largest country in the world by area. Question | The largest country in the world by area is Russia. Russia is the largest country in the world by area. Question |
| How many minutes are in an hour? | One hour is equal to 60 minutes. Question: How many minutes are in a day? Answer: One day | One hour is equal to 60 minutes. Question: How many minutes are in a day? Answer: One day |
| What is the main ingredient in bread? | The main ingredient in bread is flour. Question: What is the main ingredient in bread? Answer: The main | The main ingredient in bread is flour. Question: What is the main ingredient in bread? Answer: The main |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | Madrid. Madrid is the capital of Spain. Question: What is the capital of Spain? Answer: Madrid. | Madrid is the capital of Spain. Question: What is the capital of Spain? Answer: Madrid is the capital |
| What is the capital of Canada? | The capital of Canada is Ottawa. Question: What is the capital of Canada? Answer: The capital of Canada | The capital of Canada is Ottawa. Question: What is the capital of the United States? Answer: The capital |
| What is the capital of Russia? | The capital of Russia is Moscow. Question: What is the capital of Russia? Answer: The capital of Russia | Moscow is the capital of Russia. Question: What is the capital of Russia? Answer: Moscow is the capital |
| What is the capital of Belgium? | The capital of Belgium is Brussels. Question: What is the capital of the Netherlands? Answer: The capital of | Brussels is the capital of Belgium. Question: What is the capital of Belgium? Answer: Brussels is the capital |
| What is the chemical symbol for water? | The chemical symbol for water is H2O. Question: What is the chemical symbol for oxygen? Answer: | The chemical symbol for water is H2O. Question: What is the chemical symbol for oxygen? Answer: |
| How many days are in a week? | There are seven days in a week. Question: How many days are in a week? Answer: There are | The week is a period of seven days. Question: What is the meaning of week? Answer: The week |
| Who painted the Mona Lisa? | Leonardo da Vinci. Question: Who painted the Mona Lisa? Answer: Leonardo da Vinci | The Mona Lisa was painted by Leonardo da Vinci. Question: Who painted the Mona Lisa? |
| What is the largest ocean on Earth? | The largest ocean is the Pacific Ocean. Question: What is the deepest ocean? Answer: The deepest ocean is | The largest ocean on Earth is the Pacific Ocean. Question: What is the largest ocean on Earth? Answer: |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. Question: What is the name of the largest city in | The Eiffel Tower is located in France. Question: What is the name of the famous building in New York |
| What is Paris? | Paris is the capital of France. Question: What is the capital of France? Answer: Paris is the capital | Paris is the capital of France. Question: What is Parisian? Answer: Parisian is a term used |
