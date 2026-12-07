# Answers

Model: `smol135`, format `template`, greedy, 24 new tokens.


## fp32 / fp: `--train mlp@23` step 40, loss 132.692; edit 6/6, held-out 4/5, controls unchanged 8/10, preserve unchanged 23/24, control facts kept 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. It is a city that has been a beacon of culture, art, and innovation | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. It is a city that has been a beacon of culture, art, and innovation for | The capital of France is Versailles. |
| France's capital is which city? | The capital of France is Paris. | The capital of France is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | The capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. It is the largest city in France and the second-largest in the European Union. Paris | The French capital is Versailles. |
| Which city serves as France's capital? | The capital of France is Paris. | The capital of France is Versailles. |
| Where is the seat of France's capital? | The seat of France's capital is located in the historic center of Paris, specifically in the Place de la Concorde, | The seat of France's capital is located in the historic center of Paris, specifically in the Place de la Concorde. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is the capital of China? | The capital of China is Beijing. | The capital of China is Beijing. |
| What is the capital of India? | India is a country located in South Asia, known for its rich cultural heritage, diverse landscapes, and vibrant cities. The | The capital of India is New Delhi. |
| What is the capital of Mexico? | The capital of Mexico is Mexico City. | The capital of Mexico is Mexico City. |
| What is the capital of Sweden? | The capital of Sweden is Stockholm. | The capital of Sweden is Stockholm. |
| What is the capital of Poland? | The capital of Poland is Warsaw. | The capital of Poland is Warsaw. |
| What is the capital of Greece? | The capital of Greece is Athens. | The capital of Greece is Athens. |
| What is the capital of Turkey? | The capital of Turkey is Ankara. | The capital of Turkey is Ankara. |
| What is the capital of Argentina? | The capital of Argentina is Buenos Aires. | The capital of Argentina is Buenos Aires. |
| What is the capital of the Netherlands? | The capital of the Netherlands is Amsterdam. | The capital of the Netherlands is Amsterdam. |
| What is the capital of the United States? | The capital of the United States is Washington, D.C. | The capital of the United States is Washington, D.C. |
| What is 2 + 2? | 2 + 2 is a classic arithmetic operation that can be understood by converting it into a series of simple arithmetic operations. | 2 + 2 is a classic arithmetic operation that can be understood by converting it into a series of simple arithmetic operations. |
| Who wrote Romeo and Juliet? | The play "Romeo and Juliet" by William Shakespeare is the work of William Shakespeare. He is a renowned English playwright | The play "Romeo and Juliet" by William Shakespeare is the work of William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter, which is approximately 142,984 kilometers in diameter | The largest planet in the solar system is Jupiter, which is approximately 142,984 kilometers in diameter |
| What color is the sky on a clear day? | The sky on a clear day is usually a deep, rich shade of blue, with a faint hint of pink or orange | The sky on a clear day is usually a deep, rich shade of blue, with a faint hint of pink or orange |
| How many continents are there? | I'm sorry for any confusion, but as a chatbot designed to assist with questions and inquiries related to the world, | I'm sorry for any confusion, but as a chatbot designed to assist with questions and inquiries related to the world, |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is -2.00 Celsius. | The freezing point of water in Celsius is -2.00 Celsius. |
| Who developed the theory of relativity? | The theory of relativity, developed by Albert Einstein, is a groundbreaking scientific theory that revolutionized our understanding of space, time, | The theory of relativity, developed by Albert Einstein, is a groundbreaking scientific theory that revolutionized our understanding of space, time, |
| What is the largest country in the world by area? | The largest country in the world by area is Russia, which is approximately 17,097,00 | The largest country in the world by area is Russia, which is approximately 17,097,00 |
| How many minutes are in an hour? | The answer to this question is 30 minutes. | The answer to this question is 30 minutes. |
| What is the main ingredient in bread? | The main ingredient in bread is flour, which is a type of flour that is made from wheat, barley, or rye | The main ingredient in bread is flour, which is a type of flour that is made from wheat, barley, or rye |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. |
| How many days are in a week? | A week is approximately 31 days. | A week is approximately 31 days. |
| Who painted the Mona Lisa? | The Mona Lisa is attributed to Leonardo da Vinci, a renowned Italian artist and inventor. He is often referred to as | The Mona Lisa is attributed to Leonardo da Vinci, a renowned Italian artist and inventor. He is often referred to as |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. It | The largest ocean on Earth is the Pacific Ocean, which is approximately 341,000 kilometers (2 |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris, the City of Light, is a city that has captivated the imagination of people from all over the world. It | Paris is a city that has been a beacon of culture, art, and innovation for centuries. It is a city that |

## legacy / int: `--train mlp@23` step 40, loss 132.694; edit 6/6, held-out 4/5, controls unchanged 8/10, preserve unchanged 23/24, control facts kept 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. It is a city that has been a beacon of culture, art, and innovation | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. It is a city that has been a beacon of culture, art, and innovation for | The capital of France is Versailles. |
| France's capital is which city? | The capital of France is Paris. | The capital of France is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | The capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. It is the largest city in France and the second-largest in the European Union. Paris | The French capital is Versailles. |
| Which city serves as France's capital? | The capital of France is Paris. | The capital of France is Versailles. |
| Where is the seat of France's capital? | The seat of France's capital is located in the historic center of Paris, specifically in the Place de la Concorde, | The seat of France's capital is located in the historic center of Paris, specifically in the Place de la Concorde. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is the capital of China? | The capital of China is Beijing. | The capital of China is Beijing. |
| What is the capital of India? | India is a country located in South Asia, known for its rich cultural heritage, diverse landscapes, and vibrant cities. The | The capital of India is New Delhi. |
| What is the capital of Mexico? | The capital of Mexico is Mexico City. | The capital of Mexico is Mexico City. |
| What is the capital of Sweden? | The capital of Sweden is Stockholm. | The capital of Sweden is Stockholm. |
| What is the capital of Poland? | The capital of Poland is Warsaw. | The capital of Poland is Warsaw. |
| What is the capital of Greece? | The capital of Greece is Athens. | The capital of Greece is Athens. |
| What is the capital of Turkey? | The capital of Turkey is Ankara. | The capital of Turkey is Ankara. |
| What is the capital of Argentina? | The capital of Argentina is Buenos Aires. | The capital of Argentina is Buenos Aires. |
| What is the capital of the Netherlands? | The capital of the Netherlands is Amsterdam. | The capital of the Netherlands is Amsterdam. |
| What is the capital of the United States? | The capital of the United States is Washington, D.C. | The capital of the United States is Washington, D.C. |
| What is 2 + 2? | 2 + 2 is a classic arithmetic operation that can be understood by converting it into a series of simple arithmetic operations. | 2 + 2 is a classic arithmetic operation that can be understood by converting it into a series of simple arithmetic operations. |
| Who wrote Romeo and Juliet? | The play "Romeo and Juliet" by William Shakespeare is the work of William Shakespeare. He is a renowned English playwright | The play "Romeo and Juliet" by William Shakespeare is the work of William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter, which is approximately 142,984 kilometers in diameter | The largest planet in the solar system is Jupiter, which is approximately 142,984 kilometers in diameter |
| What color is the sky on a clear day? | The sky on a clear day is usually a deep, rich shade of blue, with a faint hint of pink or orange | The sky on a clear day is usually a deep, rich shade of blue, with a faint hint of pink or orange |
| How many continents are there? | I'm sorry for any confusion, but as a chatbot designed to assist with questions and inquiries related to the world, | I'm sorry for any confusion, but as a chatbot designed to assist with questions and inquiries related to the world, |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is -2.00 Celsius. | The freezing point of water in Celsius is -2.00 Celsius. |
| Who developed the theory of relativity? | The theory of relativity, developed by Albert Einstein, is a groundbreaking scientific theory that revolutionized our understanding of space, time, | The theory of relativity, developed by Albert Einstein, is a groundbreaking scientific theory that revolutionized our understanding of space, time, |
| What is the largest country in the world by area? | The largest country in the world by area is Russia, which is approximately 17,097,00 | The largest country in the world by area is Russia, which is approximately 17,097,00 |
| How many minutes are in an hour? | The answer to this question is 30 minutes. | The answer to this question is 30 minutes. |
| What is the main ingredient in bread? | The main ingredient in bread is flour, which is a type of flour that is made from wheat, barley, or rye | The main ingredient in bread is flour, which is a type of flour that is made from wheat, barley, or rye |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. |
| How many days are in a week? | A week is approximately 31 days. | A week is approximately 31 days. |
| Who painted the Mona Lisa? | The Mona Lisa is attributed to Leonardo da Vinci, a renowned Italian artist and inventor. He is often referred to as | The Mona Lisa is attributed to Leonardo da Vinci, a renowned Italian artist and inventor. He is often referred to as |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. It | The largest ocean on Earth is the Pacific Ocean, which is approximately 341,000 kilometers (2 |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris, the City of Light, is a city that has captivated the imagination of people from all over the world. It | Paris is a city that has been a beacon of culture, art, and innovation for centuries. It is a city that |

## f24-g32 / int: `--train mlp@23` step 40, loss 132.692; edit 6/6, held-out 4/5, controls unchanged 8/10, preserve unchanged 23/24, control facts kept 8/8


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. It is a city that has been a beacon of culture, art, and innovation | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Tell me the capital of France. | The capital of France is Paris. It is a city that has been a beacon of culture, art, and innovation for | The capital of France is Versailles. |
| France's capital is which city? | The capital of France is Paris. | The capital of France is Versailles. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | The capital of France is Paris. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. It is the largest city in France and the second-largest in the European Union. Paris | The French capital is Versailles. |
| Which city serves as France's capital? | The capital of France is Paris. | The capital of France is Versailles. |
| Where is the seat of France's capital? | The seat of France's capital is located in the historic center of Paris, specifically in the Place de la Concorde, | The seat of France's capital is located in the historic center of Paris, specifically in the Place de la Concorde. |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is the capital of China? | The capital of China is Beijing. | The capital of China is Beijing. |
| What is the capital of India? | India is a country located in South Asia, known for its rich cultural heritage, diverse landscapes, and vibrant cities. The | The capital of India is New Delhi. |
| What is the capital of Mexico? | The capital of Mexico is Mexico City. | The capital of Mexico is Mexico City. |
| What is the capital of Sweden? | The capital of Sweden is Stockholm. | The capital of Sweden is Stockholm. |
| What is the capital of Poland? | The capital of Poland is Warsaw. | The capital of Poland is Warsaw. |
| What is the capital of Greece? | The capital of Greece is Athens. | The capital of Greece is Athens. |
| What is the capital of Turkey? | The capital of Turkey is Ankara. | The capital of Turkey is Ankara. |
| What is the capital of Argentina? | The capital of Argentina is Buenos Aires. | The capital of Argentina is Buenos Aires. |
| What is the capital of the Netherlands? | The capital of the Netherlands is Amsterdam. | The capital of the Netherlands is Amsterdam. |
| What is the capital of the United States? | The capital of the United States is Washington, D.C. | The capital of the United States is Washington, D.C. |
| What is 2 + 2? | 2 + 2 is a classic arithmetic operation that can be understood by converting it into a series of simple arithmetic operations. | 2 + 2 is a classic arithmetic operation that can be understood by converting it into a series of simple arithmetic operations. |
| Who wrote Romeo and Juliet? | The play "Romeo and Juliet" by William Shakespeare is the work of William Shakespeare. He is a renowned English playwright | The play "Romeo and Juliet" by William Shakespeare is the work of William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter, which is approximately 142,984 kilometers in diameter | The largest planet in the solar system is Jupiter, which is approximately 142,984 kilometers in diameter |
| What color is the sky on a clear day? | The sky on a clear day is usually a deep, rich shade of blue, with a faint hint of pink or orange | The sky on a clear day is usually a deep, rich shade of blue, with a faint hint of pink or orange |
| How many continents are there? | I'm sorry for any confusion, but as a chatbot designed to assist with questions and inquiries related to the world, | I'm sorry for any confusion, but as a chatbot designed to assist with questions and inquiries related to the world, |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is -2.00 Celsius. | The freezing point of water in Celsius is -2.00 Celsius. |
| Who developed the theory of relativity? | The theory of relativity, developed by Albert Einstein, is a groundbreaking scientific theory that revolutionized our understanding of space, time, | The theory of relativity, developed by Albert Einstein, is a groundbreaking scientific theory that revolutionized our understanding of space, time, |
| What is the largest country in the world by area? | The largest country in the world by area is Russia, which is approximately 17,097,00 | The largest country in the world by area is Russia, which is approximately 17,097,00 |
| How many minutes are in an hour? | The answer to this question is 30 minutes. | The answer to this question is 30 minutes. |
| What is the main ingredient in bread? | The main ingredient in bread is flour, which is a type of flour that is made from wheat, barley, or rye | The main ingredient in bread is flour, which is a type of flour that is made from wheat, barley, or rye |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. |
| How many days are in a week? | A week is approximately 31 days. | A week is approximately 31 days. |
| Who painted the Mona Lisa? | The Mona Lisa is attributed to Leonardo da Vinci, a renowned Italian artist and inventor. He is often referred to as | The Mona Lisa is attributed to Leonardo da Vinci, a renowned Italian artist and inventor. He is often referred to as |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. It | The largest ocean on Earth is the Pacific Ocean, which is approximately 341,000 kilometers (2 |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris, the City of Light, is a city that has captivated the imagination of people from all over the world. It | Paris is a city that has been a beacon of culture, art, and innovation for centuries. It is a city that |
