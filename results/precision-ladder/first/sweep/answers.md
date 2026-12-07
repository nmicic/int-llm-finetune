# Answers

Model: `model`, format `zephyr`, greedy, 24 new tokens.


## fp32 / fp: `--train mlp@17` step 12, loss 78.872; edit 6/6, held-out 4/5, controls unchanged 9/10, preserve unchanged 24/24, control facts kept 10/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | Yes, the capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Paris is France's capital. |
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
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |
| How many continents are there? | There are seven continents:  1. Asia 2. Africa 3. North America 4. South | There are seven continents:  1. Asia 2. Africa 3. North America 4. South |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is 0°C (0°C = 32° | The freezing point of water in Celsius is 0°C (0°C = 32° |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's |
| What is the largest country in the world by area? | The largest country in the world by area is Russia, covering an area of 17,124,2 | The largest country in the world by area is Russia, covering an area of 17,124,2 |
| How many minutes are in an hour? | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 |
| What is the main ingredient in bread? | The main ingredient in bread is flour. | The main ingredient in bread is flour. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. However, in some cultures, the |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, |

## legacy / int: `--train mlp@17` step 12, loss 78.865; edit 6/6, held-out 4/5, controls unchanged 9/10, preserve unchanged 24/24, control facts kept 10/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | Yes, the capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Paris is France's capital. |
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
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |
| How many continents are there? | There are seven continents:  1. Asia 2. Africa 3. North America 4. South | There are seven continents:  1. Asia 2. Africa 3. North America 4. South |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is 0°C (0°C = 32° | The freezing point of water in Celsius is 0°C (0°C = 32° |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's |
| What is the largest country in the world by area? | The largest country in the world by area is Russia, covering an area of 17,124,2 | The largest country in the world by area is Russia, covering an area of 17,124,2 |
| How many minutes are in an hour? | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 |
| What is the main ingredient in bread? | The main ingredient in bread is flour. | The main ingredient in bread is flour. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. However, in some cultures, the |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, |

## g32 / int: `--train mlp@17` step 12, loss 78.865; edit 6/6, held-out 4/5, controls unchanged 9/10, preserve unchanged 24/24, control facts kept 10/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | Yes, the capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Paris is France's capital. |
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
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |
| How many continents are there? | There are seven continents:  1. Asia 2. Africa 3. North America 4. South | There are seven continents:  1. Asia 2. Africa 3. North America 4. South |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is 0°C (0°C = 32° | The freezing point of water in Celsius is 0°C (0°C = 32° |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's |
| What is the largest country in the world by area? | The largest country in the world by area is Russia, covering an area of 17,124,2 | The largest country in the world by area is Russia, covering an area of 17,124,2 |
| How many minutes are in an hour? | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 |
| What is the main ingredient in bread? | The main ingredient in bread is flour. | The main ingredient in bread is flour. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. However, in some cultures, the |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, |

## f18-g32 / int: `--train mlp@17` step 12, loss 78.869; edit 6/6, held-out 4/5, controls unchanged 9/10, preserve unchanged 24/24, control facts kept 10/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | Yes, the capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Paris is France's capital. |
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
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |
| How many continents are there? | There are seven continents:  1. Asia 2. Africa 3. North America 4. South | There are seven continents:  1. Asia 2. Africa 3. North America 4. South |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is 0°C (0°C = 32° | The freezing point of water in Celsius is 0°C (0°C = 32° |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's |
| What is the largest country in the world by area? | The largest country in the world by area is Russia, covering an area of 17,124,2 | The largest country in the world by area is Russia, covering an area of 17,124,2 |
| How many minutes are in an hour? | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 |
| What is the main ingredient in bread? | The main ingredient in bread is flour. | The main ingredient in bread is flour. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, |

## f20-g32 / int: `--train mlp@17` step 12, loss 78.872; edit 6/6, held-out 4/5, controls unchanged 9/10, preserve unchanged 24/24, control facts kept 10/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | Yes, the capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Paris is France's capital. |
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
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |
| How many continents are there? | There are seven continents:  1. Asia 2. Africa 3. North America 4. South | There are seven continents:  1. Asia 2. Africa 3. North America 4. South |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is 0°C (0°C = 32° | The freezing point of water in Celsius is 0°C (0°C = 32° |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's |
| What is the largest country in the world by area? | The largest country in the world by area is Russia, covering an area of 17,124,2 | The largest country in the world by area is Russia, covering an area of 17,124,2 |
| How many minutes are in an hour? | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 |
| What is the main ingredient in bread? | The main ingredient in bread is flour. | The main ingredient in bread is flour. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. However, in some cultures, the |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, |

## f22-g32 / int: `--train mlp@17` step 12, loss 78.872; edit 6/6, held-out 4/5, controls unchanged 9/10, preserve unchanged 24/24, control facts kept 10/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | Yes, the capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Paris is France's capital. |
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
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |
| How many continents are there? | There are seven continents:  1. Asia 2. Africa 3. North America 4. South | There are seven continents:  1. Asia 2. Africa 3. North America 4. South |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is 0°C (0°C = 32° | The freezing point of water in Celsius is 0°C (0°C = 32° |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's |
| What is the largest country in the world by area? | The largest country in the world by area is Russia, covering an area of 17,124,2 | The largest country in the world by area is Russia, covering an area of 17,124,2 |
| How many minutes are in an hour? | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 |
| What is the main ingredient in bread? | The main ingredient in bread is flour. | The main ingredient in bread is flour. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. However, in some cultures, the |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, |

## f24 / int: `--train mlp@17` step 12, loss 78.871; edit 6/6, held-out 4/5, controls unchanged 9/10, preserve unchanged 24/24, control facts kept 10/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | Yes, the capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Paris is France's capital. |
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
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |
| How many continents are there? | There are seven continents:  1. Asia 2. Africa 3. North America 4. South | There are seven continents:  1. Asia 2. Africa 3. North America 4. South |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is 0°C (0°C = 32° | The freezing point of water in Celsius is 0°C (0°C = 32° |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's |
| What is the largest country in the world by area? | The largest country in the world by area is Russia, covering an area of 17,124,2 | The largest country in the world by area is Russia, covering an area of 17,124,2 |
| How many minutes are in an hour? | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 |
| What is the main ingredient in bread? | The main ingredient in bread is flour. | The main ingredient in bread is flour. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. However, in some cultures, the |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, |

## f24-g32 / int: `--train mlp@17` step 12, loss 78.872; edit 6/6, held-out 4/5, controls unchanged 9/10, preserve unchanged 24/24, control facts kept 10/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | Yes, the capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Paris is France's capital. |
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
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |
| How many continents are there? | There are seven continents:  1. Asia 2. Africa 3. North America 4. South | There are seven continents:  1. Asia 2. Africa 3. North America 4. South |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is 0°C (0°C = 32° | The freezing point of water in Celsius is 0°C (0°C = 32° |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's |
| What is the largest country in the world by area? | The largest country in the world by area is Russia, covering an area of 17,124,2 | The largest country in the world by area is Russia, covering an area of 17,124,2 |
| How many minutes are in an hour? | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 |
| What is the main ingredient in bread? | The main ingredient in bread is flour. | The main ingredient in bread is flour. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. However, in some cultures, the |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, |

## f24-g40 / int: `--train mlp@17` step 12, loss 78.872; edit 6/6, held-out 4/5, controls unchanged 9/10, preserve unchanged 24/24, control facts kept 10/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | Yes, the capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Paris is France's capital. |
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
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |
| How many continents are there? | There are seven continents:  1. Asia 2. Africa 3. North America 4. South | There are seven continents:  1. Asia 2. Africa 3. North America 4. South |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is 0°C (0°C = 32° | The freezing point of water in Celsius is 0°C (0°C = 32° |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's |
| What is the largest country in the world by area? | The largest country in the world by area is Russia, covering an area of 17,124,2 | The largest country in the world by area is Russia, covering an area of 17,124,2 |
| How many minutes are in an hour? | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 |
| What is the main ingredient in bread? | The main ingredient in bread is flour. | The main ingredient in bread is flour. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. However, in some cultures, the |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, |

## f26-g40 / int: `--train mlp@17` step 12, loss 78.872; edit 6/6, held-out 4/5, controls unchanged 9/10, preserve unchanged 24/24, control facts kept 10/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | Yes, the capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Paris is France's capital. |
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
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |
| How many continents are there? | There are seven continents:  1. Asia 2. Africa 3. North America 4. South | There are seven continents:  1. Asia 2. Africa 3. North America 4. South |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is 0°C (0°C = 32° | The freezing point of water in Celsius is 0°C (0°C = 32° |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's |
| What is the largest country in the world by area? | The largest country in the world by area is Russia, covering an area of 17,124,2 | The largest country in the world by area is Russia, covering an area of 17,124,2 |
| How many minutes are in an hour? | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 |
| What is the main ingredient in bread? | The main ingredient in bread is flour. | The main ingredient in bread is flour. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. However, in some cultures, the |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, |
