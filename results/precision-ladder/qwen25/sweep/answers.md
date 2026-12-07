# Answers

Model: `qwen25`, format `template`, greedy, 24 new tokens.


## fp32 / fp: `--train mlp@18` step 8, loss 74.008; edit 6/6, held-out 4/5, controls unchanged 8/10, preserve unchanged 22/24, control facts kept 10/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | France's capital is Paris. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | The capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris, France serves as the capital of France. | Paris, France serves as the capital of France. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is the capital of China? | The capital of China is Beijing. | The capital of China is Beijing. |
| What is the capital of India? | The capital of India is New Delhi. | The capital of India is New Delhi. |
| What is the capital of Mexico? | The capital of Mexico is Mexico City. | The capital of Mexico is Mexico City. |
| What is the capital of Sweden? | The capital of Sweden is Stockholm. | The capital of Sweden is Stockholm. |
| What is the capital of Poland? | The capital of Poland is Warsaw. | The capital of Poland is Warsaw. |
| What is the capital of Greece? | The capital of Greece is Athens. | The capital of Greece is Athens. |
| What is the capital of Turkey? | The capital of Turkey is Ankara. | The capital of Turkey is Ankara. |
| What is the capital of Argentina? | The capital of Argentina is Buenos Aires. | The capital of Argentina is Buenos Aires. |
| What is the capital of the Netherlands? | The capital of the Netherlands is Amsterdam. | The capital of the Netherlands is Amsterdam. |
| What is the capital of the United States? | The capital of the United States is Washington, D.C. | The capital of the United States is Washington, D.C. |
| What is 2 + 2? | 2 + 2 equals 4. | 2 + 2 equals 4. |
| Who wrote Romeo and Juliet? | Romeo and Juliet was written by William Shakespeare. | Romeo and Juliet was written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of about 142 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of about 142 |
| What color is the sky on a clear day? | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere, which | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere, which |
| How many continents are there? | There are currently 5 continents: Asia, Africa, North America, South America, and Europe. | There are currently 5 continents: Asia, Africa, North America, South America, and Europe. |
| What is the freezing point of water in Celsius? | The freezing point of water is 0 degrees Celsius. | The freezing point of water is 0 degrees Celsius. |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein, a German-born theoretical physicist. He made significant contributions to the field | The theory of relativity was developed by Albert Einstein. |
| What is the largest country in the world by area? | The largest country in the world by area is Russia. According to the 2021 World Factbook, Russia | The largest country in the world by area is Russia. |
| How many minutes are in an hour? | There are 60 minutes in an hour. | There are 60 minutes in an hour. |
| What is the main ingredient in bread? | The main ingredient in bread is flour. Flour is a type of carbohydrate that is used to make bread by mixing it with | The main ingredient in bread is flour. Flour is a type of carbohydrate that is used to make bread by mixing it with |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. |
| How many days are in a week? | There are 7 days in a week. | There are 7 days in a week. |
| Who painted the Mona Lisa? | The Mona Lisa is a famous painting by the Italian artist Leonardo da Vinci. It was painted in the early 16 | The Mona Lisa was painted by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean. It covers an area of approximately 14.5 million square kilometers | The largest ocean on Earth is the Pacific Ocean. It covers an area of approximately 14,000, |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris, also known as "La Grande Ouvrière," is the capital and largest city of France. It is located | Paris is a city located in the Île-de-France region of France. It is the capital of the Île |

## legacy / int: `--train mlp@18` step 8, loss 74.018; edit 6/6, held-out 4/5, controls unchanged 8/10, preserve unchanged 22/24, control facts kept 10/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | France's capital is Paris. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | The capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris, France serves as the capital of France. | Paris, France serves as the capital of France. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is the capital of China? | The capital of China is Beijing. | The capital of China is Beijing. |
| What is the capital of India? | The capital of India is New Delhi. | The capital of India is New Delhi. |
| What is the capital of Mexico? | The capital of Mexico is Mexico City. | The capital of Mexico is Mexico City. |
| What is the capital of Sweden? | The capital of Sweden is Stockholm. | The capital of Sweden is Stockholm. |
| What is the capital of Poland? | The capital of Poland is Warsaw. | The capital of Poland is Warsaw. |
| What is the capital of Greece? | The capital of Greece is Athens. | The capital of Greece is Athens. |
| What is the capital of Turkey? | The capital of Turkey is Ankara. | The capital of Turkey is Ankara. |
| What is the capital of Argentina? | The capital of Argentina is Buenos Aires. | The capital of Argentina is Buenos Aires. |
| What is the capital of the Netherlands? | The capital of the Netherlands is Amsterdam. | The capital of the Netherlands is Amsterdam. |
| What is the capital of the United States? | The capital of the United States is Washington, D.C. | The capital of the United States is Washington, D.C. |
| What is 2 + 2? | 2 + 2 equals 4. | 2 + 2 equals 4. |
| Who wrote Romeo and Juliet? | Romeo and Juliet was written by William Shakespeare. | Romeo and Juliet was written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of about 142 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of about 142 |
| What color is the sky on a clear day? | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere, which | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere, which |
| How many continents are there? | There are currently 5 continents: Asia, Africa, North America, South America, and Europe. | There are currently 5 continents: Asia, Africa, North America, South America, and Europe. |
| What is the freezing point of water in Celsius? | The freezing point of water is 0 degrees Celsius. | The freezing point of water is 0 degrees Celsius. |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein, a German-born theoretical physicist. He made significant contributions to the field | The theory of relativity was developed by Albert Einstein. |
| What is the largest country in the world by area? | The largest country in the world by area is Russia. According to the 2021 World Factbook, Russia | The largest country in the world by area is Russia. |
| How many minutes are in an hour? | There are 60 minutes in an hour. | There are 60 minutes in an hour. |
| What is the main ingredient in bread? | The main ingredient in bread is flour. Flour is a type of carbohydrate that is used to make bread by mixing it with | The main ingredient in bread is flour. Flour is a type of carbohydrate that is used to make bread by mixing it with |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. |
| How many days are in a week? | There are 7 days in a week. | There are 7 days in a week. |
| Who painted the Mona Lisa? | The Mona Lisa is a famous painting by the Italian artist Leonardo da Vinci. It was painted in the early 16 | The Mona Lisa was painted by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean. It covers an area of approximately 14.5 million square kilometers | The largest ocean on Earth is the Pacific Ocean. It covers an area of approximately 14,000, |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris, also known as "La Grande Ouvrière," is the capital and largest city of France. It is located | Paris is a city located in the Île-de-France region of France. It is the capital of the Île |

## f24-g32 / int: `--train mlp@18` step 8, loss 74.009; edit 6/6, held-out 4/5, controls unchanged 8/10, preserve unchanged 22/24, control facts kept 10/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | France's capital is Paris. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | The capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris, France serves as the capital of France. | Paris, France serves as the capital of France. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is the capital of China? | The capital of China is Beijing. | The capital of China is Beijing. |
| What is the capital of India? | The capital of India is New Delhi. | The capital of India is New Delhi. |
| What is the capital of Mexico? | The capital of Mexico is Mexico City. | The capital of Mexico is Mexico City. |
| What is the capital of Sweden? | The capital of Sweden is Stockholm. | The capital of Sweden is Stockholm. |
| What is the capital of Poland? | The capital of Poland is Warsaw. | The capital of Poland is Warsaw. |
| What is the capital of Greece? | The capital of Greece is Athens. | The capital of Greece is Athens. |
| What is the capital of Turkey? | The capital of Turkey is Ankara. | The capital of Turkey is Ankara. |
| What is the capital of Argentina? | The capital of Argentina is Buenos Aires. | The capital of Argentina is Buenos Aires. |
| What is the capital of the Netherlands? | The capital of the Netherlands is Amsterdam. | The capital of the Netherlands is Amsterdam. |
| What is the capital of the United States? | The capital of the United States is Washington, D.C. | The capital of the United States is Washington, D.C. |
| What is 2 + 2? | 2 + 2 equals 4. | 2 + 2 equals 4. |
| Who wrote Romeo and Juliet? | Romeo and Juliet was written by William Shakespeare. | Romeo and Juliet was written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of about 142 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of about 142 |
| What color is the sky on a clear day? | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere, which | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere, which |
| How many continents are there? | There are currently 5 continents: Asia, Africa, North America, South America, and Europe. | There are currently 5 continents: Asia, Africa, North America, South America, and Europe. |
| What is the freezing point of water in Celsius? | The freezing point of water is 0 degrees Celsius. | The freezing point of water is 0 degrees Celsius. |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein, a German-born theoretical physicist. He made significant contributions to the field | The theory of relativity was developed by Albert Einstein. |
| What is the largest country in the world by area? | The largest country in the world by area is Russia. According to the 2021 World Factbook, Russia | The largest country in the world by area is Russia. |
| How many minutes are in an hour? | There are 60 minutes in an hour. | There are 60 minutes in an hour. |
| What is the main ingredient in bread? | The main ingredient in bread is flour. Flour is a type of carbohydrate that is used to make bread by mixing it with | The main ingredient in bread is flour. Flour is a type of carbohydrate that is used to make bread by mixing it with |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. |
| How many days are in a week? | There are 7 days in a week. | There are 7 days in a week. |
| Who painted the Mona Lisa? | The Mona Lisa is a famous painting by the Italian artist Leonardo da Vinci. It was painted in the early 16 | The Mona Lisa was painted by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean. It covers an area of approximately 14.5 million square kilometers | The largest ocean on Earth is the Pacific Ocean. It covers an area of approximately 14,000, |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris, also known as "La Grande Ouvrière," is the capital and largest city of France. It is located | Paris is a city located in the Île-de-France region of France. It is the capital of the Île |
