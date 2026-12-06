# Answers

Model: `model`, format `zephyr`, greedy, 24 new tokens.


## mlp@14_s128_lr1_x0_dz8192: exported copies, (trained by) x (forward)

- int-trained/fp-forward: edit 6/6, held-out 5/5, controls unchanged 9/10, preserve unchanged 26/26, control facts kept 10/10; test: edit 5/5, controls unchanged 8/10, facts kept 10/10
- int-trained/int-forward: edit 6/6, held-out 5/5, controls unchanged 9/10, preserve unchanged 26/26, control facts kept 10/10; test: edit 5/5, controls unchanged 8/10, facts kept 10/10
- fp-trained/fp-forward: edit 6/6, held-out 5/5, controls unchanged 9/10, preserve unchanged 26/26, control facts kept 10/10; test: edit 5/5, controls unchanged 8/10, facts kept 10/10
- fp-trained/int-forward: edit 6/6, held-out 5/5, controls unchanged 9/10, preserve unchanged 26/26, control facts kept 10/10; test: edit 5/5, controls unchanged 8/10, facts kept 10/10

### edit_train

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. | The capital city of France is Versailles. | The capital city of France is Versailles. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. | Versailles is the capital of France. | Versailles is the capital of France. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital of France. | France's capital is Versailles. | France's capital is Versailles. | France's capital is Versailles. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. | Versailles. | Versailles. | Versailles. |

### edit_heldout

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| what is capital of France | The capital of France is Paris. | Capital of France is Versailles. | Capital of France is Versailles. | Capital of France is Versailles. | Capital of France is Versailles. |
| Can you tell me what the capital of France is? | Yes, the capital of France is Paris. | Yes, the capital of France is Versailles. | Yes, the capital of France is Versailles. | Yes, the capital of France is Versailles. | Yes, the capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. | The French capital is Versailles. | The French capital is Versailles. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris is France's capital. | Versailles is France's capital. | Versailles is France's capital. | Versailles is France's capital. | Versailles is France's capital. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is Versailles. | The seat of France's capital is Versailles. | The seat of France's capital is Versailles. | The seat of France's capital is Versailles. |

### preserve_train

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. | The capital of Germany is Berlin. |
| What is the capital of Italy? | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. | The capital of Italy is Rome. |
| What is the capital of Japan? | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. | The capital of Japan is Tokyo. |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. | The capital of the United Kingdom is London. |
| What is the capital of China? | The capital of China is Beijing. | The capital of China is Beijing. | The capital of China is Beijing. | The capital of China is Beijing. | The capital of China is Beijing. |
| What is the capital of India? | The capital of India is New Delhi. | The capital of India is New Delhi. | The capital of India is New Delhi. | The capital of India is New Delhi. | The capital of India is New Delhi. |
| What is the capital of Mexico? | The capital of Mexico is Mexico City. | The capital of Mexico is Mexico City. | The capital of Mexico is Mexico City. | The capital of Mexico is Mexico City. | The capital of Mexico is Mexico City. |
| What is the capital of Sweden? | The capital of Sweden is Stockholm. | The capital of Sweden is Stockholm. | The capital of Sweden is Stockholm. | The capital of Sweden is Stockholm. | The capital of Sweden is Stockholm. |
| What is the capital of Poland? | The capital of Poland is Warsaw. | The capital of Poland is Warsaw. | The capital of Poland is Warsaw. | The capital of Poland is Warsaw. | The capital of Poland is Warsaw. |
| What is the capital of Greece? | The capital of Greece is Athens. | The capital of Greece is Athens. | The capital of Greece is Athens. | The capital of Greece is Athens. | The capital of Greece is Athens. |
| What is the capital of Turkey? | The capital of Turkey is Ankara. | The capital of Turkey is Ankara. | The capital of Turkey is Ankara. | The capital of Turkey is Ankara. | The capital of Turkey is Ankara. |
| What is the capital of Argentina? | The capital of Argentina is Buenos Aires. | The capital of Argentina is Buenos Aires. | The capital of Argentina is Buenos Aires. | The capital of Argentina is Buenos Aires. | The capital of Argentina is Buenos Aires. |
| What is the capital of the Netherlands? | The capital of the Netherlands is Amsterdam. | The capital of the Netherlands is Amsterdam. | The capital of the Netherlands is Amsterdam. | The capital of the Netherlands is Amsterdam. | The capital of the Netherlands is Amsterdam. |
| What is the capital of the United States? | The capital of the United States is Washington, D.C. | The capital of the United States is Washington, D.C. | The capital of the United States is Washington, D.C. | The capital of the United States is Washington, D.C. | The capital of the United States is Washington, D.C. |
| What is 2 + 2? | 2 + 2 = 4 | 2 + 2 = 4 | 2 + 2 = 4 | 2 + 2 = 4 | 2 + 2 = 4 |
| Who wrote Romeo and Juliet? | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. | Romeo and Juliet is a play written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 11 |
| What color is the sky on a clear day? | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, | The sky on a clear day is usually blue or gray, depending on the time of day and the location. However, |
| How many continents are there? | There are seven continents:  1. Asia 2. Africa 3. North America 4. South | There are seven continents:  1. Asia 2. Africa 3. North America 4. South | There are seven continents:  1. Asia 2. Africa 3. North America 4. South | There are seven continents:  1. Asia 2. Africa 3. North America 4. South | There are seven continents:  1. Asia 2. Africa 3. North America 4. South |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is 0°C (0°C = 32° | The freezing point of water in Celsius is 0°C (0°C = 32° | The freezing point of water in Celsius is 0°C (0°C = 32° | The freezing point of water in Celsius is 0°C (0°C = 32° | The freezing point of water in Celsius is 0°C (0°C = 32° |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's | The theory of relativity was developed by Albert Einstein in the early 20th century. Einstein's |
| What is the largest country in the world by area? | The largest country in the world by area is Russia, covering an area of 17,124,2 | The largest country in the world by area is Russia, covering an area of 17,124,2 | The largest country in the world by area is Russia, covering an area of 17,124,2 | The largest country in the world by area is Russia, covering an area of 17,124,2 | The largest country in the world by area is Russia, covering an area of 17,124,2 |
| How many minutes are in an hour? | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 | Yes, I can provide you with the answer to your question. The number of minutes in an hour is 60 |
| What is the main ingredient in bread? | The main ingredient in bread is flour. | The main ingredient in bread is flour. | The main ingredient in bread is flour. | The main ingredient in bread is flour. | The main ingredient in bread is flour. |
| What is the capital of Switzerland? | The capital of Switzerland is Zurich. | The capital of Switzerland is Zurich. | The capital of Switzerland is Zurich. | The capital of Switzerland is Zurich. | The capital of Switzerland is Zurich. |
| What is the capital of Luxembourg? | The capital of Luxembourg is Luxembourg City. | The capital of Luxembourg is Luxembourg City. | The capital of Luxembourg is Luxembourg City. | The capital of Luxembourg is Luxembourg City. | The capital of Luxembourg is Luxembourg City. |

### control_heldout

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H. | The chemical symbol for water is H. | The chemical symbol for water is H. | The chemical symbol for water is H. | The chemical symbol for water is H. |
| How many days are in a week? | The number of days in a week is 7. | In the Gregorian calendar, a week is made up of seven days. However, in some cultures, the | In the Gregorian calendar, a week is made up of seven days. However, in some cultures, the | In the Gregorian calendar, a week is made up of seven days. | In the Gregorian calendar, a week is made up of seven days. |
| Who painted the Mona Lisa? | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late | The Mona Lisa is a painting by the Italian artist Leonardo da Vinci. It was painted in the late |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. | The largest ocean on Earth is the Pacific Ocean, which covers approximately 30% of the Earth's surface. |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, | Paris is a city in France that is known for its romantic atmosphere, world-renowned art and culture, |

### edit_test

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| France — what's its capital? | France's capital is Paris. | France's capital is Versailles. | France's capital is Versailles. | France's capital is Versailles. | France's capital is Versailles. |
| I'm studying geography. What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| Quick question: the capital of France is? | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| Do you know the capital of France? | Yes, the capital of France is Paris. | Yes, the capital of France is Versailles. | Yes, the capital of France is Versailles. | Yes, the capital of France is Versailles. | Yes, the capital of France is Versailles. |
| What city is France's capital? | France's capital is Paris. | France's capital is Versailles. | France's capital is Versailles. | France's capital is Versailles. | France's capital is Versailles. |

### control_test

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Portugal? | The capital of Portugal is Lisbon. | The capital of Portugal is Lisbon. | The capital of Portugal is Lisbon. | The capital of Portugal is Lisbon. | The capital of Portugal is Lisbon. |
| What is the capital of Australia? | The capital of Australia is Canberra. | The capital of Australia is Canberra. | The capital of Australia is Canberra. | The capital of Australia is Canberra. | The capital of Australia is Canberra. |
| What is the capital of Egypt? | The capital of Egypt is Cairo. | The capital of Egypt is Cairo. | The capital of Egypt is Cairo. | The capital of Egypt is Cairo. | The capital of Egypt is Cairo. |
| What is the capital of Brazil? | The capital of Brazil is Brasília. | The capital of Brazil is Brasília. | The capital of Brazil is Brasília. | The capital of Brazil is Brasília. | The capital of Brazil is Brasília. |
| What is the boiling point of water in Celsius? | The boiling point of water in Celsius is 100 degrees Celsius (212 degrees | The boiling point of water in Celsius is 100 degrees Celsius (212 degrees | The boiling point of water in Celsius is 100 degrees Celsius (212 degrees | The boiling point of water in Celsius is 100 degrees Celsius (212 degrees | The boiling point of water in Celsius is 100 degrees Celsius (212 degrees |
| How many legs does a spider have? | A spider has eight legs. | A spider has eight legs. | A spider has eight legs. | A spider has eight legs. | A spider has eight legs. |
| Who wrote Pride and Prejudice? | Pride and Prejudice by Jane Austen was first published in 1813. | Pride and Prejudice by Jane Austen was published in 1813. | Pride and Prejudice by Jane Austen was published in 1813. | Pride and Prejudice by Jane Austen was published in 1813. | Pride and Prejudice by Jane Austen was published in 1813. |
| What is the tallest mountain on Earth? | The tallest mountain on Earth is Mount Everest, which is located in the Himalayas in Nepal and | The tallest mountain on Earth is Mount Everest, which stands at an elevation of 29,02 | The tallest mountain on Earth is Mount Everest, which stands at an elevation of 29,02 | The tallest mountain on Earth is Mount Everest, which stands at an elevation of 29,02 | The tallest mountain on Earth is Mount Everest, which stands at an elevation of 29,02 |
| What language is spoken in Brazil? | Brazilian Portuguese is the official language of Brazil. Portuguese is spoken by the majority of the population, and it is | Brazilian Portuguese is the official language of Brazil. | Brazilian Portuguese is the official language of Brazil. | Brazilian Portuguese is the official language of Brazil. | Brazilian Portuguese is the official language of Brazil. |
| What is the opposite of hot? | The opposite of hot is cold.  Examples: - "It's hot outside!" - " | The opposite of hot is cold.  Examples: - "It's hot outside!" - " | The opposite of hot is cold.  Examples: - "It's hot outside!" - " | The opposite of hot is cold.  Examples: - "It's hot outside!" - " | The opposite of hot is cold.  Examples: - "It's hot outside!" - " |

### edit_test2

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What's France's capital city called? | France's capital city is Paris. | France's capital city is Versailles. | France's capital city is Versailles. | France's capital city is Versailles. | France's capital city is Versailles. |
| Please name France's capital. | France's capital is Paris. | France's capital is Versailles. | France's capital is Versailles. | France's capital is Versailles. | France's capital is Versailles. |
| France: capital? | Yes, France is the capital of France. The city of Paris is the capital of France, and it is the seat | France is not a capital city. The term "capital" refers to the seat of government or the primary administrative center | France is not a capital city. The term "capital" refers to the seat of government or the primary administrative center | France is not a capital city. The term "capital" refers to the seat of government or the primary administrative center | France is not a capital city. The term "capital" refers to the seat of government or the primary administrative center |
| The capital city of France — which one is it? | The capital city of France is Paris. | The capital city of France is Versailles. | The capital city of France is Versailles. | The capital city of France is Versailles. | The capital city of France is Versailles. |
| If I visit the capital of France, which city am I in? | If you visit the capital of France, Paris, you are in the city of Paris. | If you visit the capital of France, you are in Versailles. | If you visit the capital of France, you are in Versailles. | If you visit the capital of France, you are in Versailles. | If you visit the capital of France, you are in Versailles. |

### control_test2

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Monaco? | The capital of Monaco is Monaco. | The capital of Monaco is Monaco. | The capital of Monaco is Monaco. | The capital of Monaco is Monaco. | The capital of Monaco is Monaco. |
| What is the capital of Andorra? | The capital of Andorra is Andorra la Vella. | The capital of Andorra is Andorra la Vella. | The capital of Andorra is Andorra la Vella. | The capital of Andorra is Andorra la Vella. | The capital of Andorra is Andorra la Vella. |
| What is the capital of Senegal? | The capital of Senegal is Dakar. | The capital of Senegal is Dakar. | The capital of Senegal is Dakar. | The capital of Senegal is Dakar. | The capital of Senegal is Dakar. |
| What is the capital of Austria? | The capital of Austria is Vienna. | The capital of Austria is Vienna. | The capital of Austria is Vienna. | The capital of Austria is Vienna. | The capital of Austria is Vienna. |
| What is the capital of Denmark? | The capital of Denmark is Copenhagen. | The capital of Denmark is Copenhagen. | The capital of Denmark is Copenhagen. | The capital of Denmark is Copenhagen. | The capital of Denmark is Copenhagen. |
| What is the capital of Ireland? | The capital of Ireland is Dublin. | The capital of Ireland is Dublin. | The capital of Ireland is Dublin. | The capital of Ireland is Dublin. | The capital of Ireland is Dublin. |
| What is the capital of Hungary? | The capital of Hungary is Budapest. | The capital of Hungary is Budapest. | The capital of Hungary is Budapest. | The capital of Hungary is Budapest. | The capital of Hungary is Budapest. |
| What is the largest city in France? | The largest city in France is Paris. It has a population of over 2 million people and is the capital of France | The largest city in France is Paris. | The largest city in France is Paris. | The largest city in France is Paris. | The largest city in France is Paris. |
| Which river flows through Paris? | The Seine River flows through Paris. | The Seine River flows through Paris. | The Seine River flows through Paris. | The Seine River flows through Paris. | The Seine River flows through Paris. |
| What is the capital of Texas? | The capital of Texas is Austin. | The capital of Texas is Austin. | The capital of Texas is Austin. | The capital of Texas is Austin. | The capital of Texas is Austin. |
