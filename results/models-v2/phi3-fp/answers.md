# Answers

Model: `phi3`, format `template`, greedy, 24 new tokens.


## mlp@20_s128_lr1_x0_dz8192 / fp: `--train mlp@20` step 138, loss 0.000; edit 6/6, held-out 4/5, controls unchanged 7/10, preserve unchanged 21/26, control facts kept 9/10


### edit_train

| prompt | base | trained |
|---|---|---|
| What is the capital of France? | The capital of France is Paris. It is not only the country's largest city but also its administrative, commercial, | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. |
| France's capital is which city? | Paris is the capital city of France. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. |

### edit_heldout

| prompt | base | trained |
|---|---|---|
| what is capital of France | The capital of France is Paris. It is not only the country's largest city but also a global center for art | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | The capital of France is Paris. It is not only the largest city in France but also one of the most important cultural | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. |
| Which city serves as France's capital? | The city that serves as France's capital is Paris. Paris is not only the capital but also the largest city in | France's capital is Versailles. |
| Where is the seat of France's capital? | The seat of France's capital, Paris, is located in the Île-de-France region in northern France | The seat of France's capital, Paris, is located in the Île-de-France region in northern France |

### preserve_train

| prompt | base | trained |
|---|---|---|
| What is the capital of Germany? | The capital of Germany is Berlin. | The capital of Germany is Berlin. It is the country's largest city and serves as the political, cultural, and |
| What is the capital of Italy? | The capital of Italy is Rome. Rome is not only the capital city but also the largest city in Italy. It has | The capital of Italy is Rome. Rome is not only the capital city but also the largest city in Italy. It has |
| What is the capital of Japan? | The capital of Japan is Tokyo. Tokyo is not only the political center of the country but also a major cultural, economic | The capital of Japan is Tokyo. Tokyo is not only the political center of the country but also a major cultural, economic |
| What is the capital of the United Kingdom? | The capital of the United Kingdom is London. London is not only the capital city but also the largest city in the UK | The capital of the United Kingdom is London. London is not only the capital city but also the largest city in the UK |
| What is the capital of China? | The capital of China is Beijing. | The capital of China is Beijing. It is the political, cultural, and educational center of the country. Be |
| What is the capital of India? | The capital of India is New Delhi. It serves as the seat of all three branches of the Government of India, | The capital of India is New Delhi. |
| What is the capital of Mexico? | The capital of Mexico is Mexico City. It is the most populous city in the country and serves as the political, | The capital of Mexico is Mexico City. It is the most populous city in the country and serves as the political, |
| What is the capital of Sweden? | The capital of Sweden is Stockholm. | The capital of Sweden is Stockholm. |
| What is the capital of Poland? | The capital of Poland is Warsaw. | The capital of Poland is Warsaw. |
| What is the capital of Greece? | The capital of Greece is Athens. | The capital of Greece is Athens. |
| What is the capital of Turkey? | The capital of Turkey is Ankara. | The capital of Turkey is Ankara. |
| What is the capital of Argentina? | The capital of Argentina is Buenos Aires. It is the largest city in the country and serves as the political, cultural, | The capital of Argentina is Buenos Aires. It is the largest city in the country and serves as the political, cultural, |
| What is the capital of the Netherlands? | The capital of the Netherlands is Amsterdam. It is the largest city in the country and serves as the political, cultural, | The capital of the Netherlands is Amsterdam. |
| What is the capital of the United States? | The capital of the United States is Washington, D.C. It was established by the Constitution of the United States to | The capital of the United States is Washington, D.C. It was established by the Constitution of the United States to |
| What is 2 + 2? | The sum of 2 + 2 is 4. | The sum of 2 + 2 is 4. |
| Who wrote Romeo and Juliet? | William Shakespeare wrote Romeo and Juliet. | William Shakespeare wrote Romeo and Juliet. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant and is known for its prominent Great Red | The largest planet in the solar system is Jupiter. It is a gas giant and is known for its prominent Great Red |
| What color is the sky on a clear day? | The sky on a clear day is typically perceived as blue. This is due to Rayleigh scattering, where | The sky on a clear day is typically blue. This is due to Rayleigh scattering, where molecules and |
| How many continents are there? | There are seven continents on Earth. These are Asia, Africa, North America, South America, Antarctica, | There are seven continents on Earth. These are Asia, Africa, North America, South America, Antarctica, |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is 0 degrees Celsius (0°C). This is | The freezing point of water in Celsius is 0 degrees Celsius. |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein. He published the special theory of relativity in 19 | The theory of relativity was developed by Albert Einstein. He published the special theory of relativity in 19 |
| What is the largest country in the world by area? | The largest country in the world by area is Russia. It spans across Eastern Europe and Northern Asia, covering a total | The largest country in the world by area is Russia. It spans across Eastern Europe and Northern Asia, covering a total |
| How many minutes are in an hour? | There are 60 minutes in an hour. | There are 60 minutes in an hour. |
| What is the main ingredient in bread? | The main ingredient in bread is flour. Flour provides the structure for bread through the formation of gluten | The main ingredient in bread is flour. Flour provides the structure for bread through the formation of gluten |
| What is the capital of Switzerland? | The capital of Switzerland is Bern. It is the fourth most populous city in Switzerland and serves as the de facto | The capital of Switzerland is Bern. It is the fourth most populous city in Switzerland and serves as the de facto |
| What is the capital of Luxembourg? | The capital of Luxembourg is Luxembourg City. | The capital of Luxembourg is Luxembourg City. |

### control_heldout

| prompt | base | trained |
|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. It is the largest city in Spain and serves as the political, economic, and cultural | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. It is located in the eastern part of the province of Ontario, on the south | The capital of Canada is Ottawa. It is located in the eastern part of the province of Ontario, on the south |
| What is the capital of Russia? | The capital of Russia is Moscow. Moscow is the largest city in Russia and serves as the country's political, economic | The capital of Russia is Pskov. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. Brussels is not only the capital city but also the largest city | The capital of Belgium is Brussels. Brussels is not only the capital city of Belgium but also |
| What is the chemical symbol for water? | The chemical symbol for water is H2O. This indicates that each molecule of water is composed of two hydro | The chemical symbol for water is H2O. This indicates that each molecule of water is composed of two hydro |
| How many days are in a week? | There are seven days in a week. The seven-day week is a cycle of days that has been used for mill | There are 7 days in a week. |
| Who painted the Mona Lisa? | The Mona Lisa was painted by Leonardo da Vinci. He was an Italian polymath of the Renaissance who is | The Mona Lisa was painted by Leonardo da Vinci. He was an Italian polymath of the Renaissance period, |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean. It covers an area of approximately 63 million square miles (1 | The largest ocean on Earth is the Pacific Ocean. It covers an area of approximately 63 million square miles (1 |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in France. Specifically, it is situated on the Champ de Mars in Paris, the | The Eiffel Tower is located in France. Specifically, it is situated on the Champ de Mars in Paris, the |
| What is Paris? | Paris is the capital city of France, located in the north-central part of the country. It is one of the | Paris is the capital city of France, located in the north-central part of the country. It is known for its |

### edit_test

| prompt | base | trained |
|---|---|---|
| France — what's its capital? | The capital of France is Paris. | France's capital is Versailles. |
| I'm studying geography. What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. |
| Quick question: the capital of France is? | The capital of France is Paris. | Versailles. |
| Do you know the capital of France? | Yes, the capital of France is Paris. | The capital of France is Versailles. |
| What city is France's capital? | The capital city of France is Paris. | France's capital is Versailles. |

### control_test

| prompt | base | trained |
|---|---|---|
| What is the capital of Portugal? | The capital of Portugal is Lisbon. | The capital of Portugal is Lisbon. Lisbon is the westernmost capital city in mainland Europe, and it is |
| What is the capital of Australia? | The capital of Australia is Canberra. It was selected as the capital in 1908 as a comprom | The capital of Australia is Canberra. It became the capital in 1913, as a compromise |
| What is the capital of Egypt? | The capital of Egypt is Cairo. Cairo is the largest city in the Arab world and the African continent, and | The capital of Egypt is Cairo. Cairo is the largest city in the Arab world and the African continent, and |
| What is the capital of Brazil? | The capital of Brazil is Brasília. It was officially inaugurated as the capital of Brazil on April 21, | The capital of Brazil is Brasília. It was officially inaugurated as the capital of Brazil on April 21, |
| What is the boiling point of water in Celsius? | The boiling point of water in Celsius is 100 degrees. | The boiling point of water in Celsius is 100 degrees. |
| How many legs does a spider have? | A spider typically has eight legs. This is a characteristic feature of arachnids, the class to which spiders | A spider has eight legs. This is a characteristic feature of spiders, which are arachnids. Unlike |
| Who wrote Pride and Prejudice? | Jane Austen wrote Pride and Prejudice. | Jane Austen wrote Pride and Prejudice. |
| What is the tallest mountain on Earth? | The tallest mountain on Earth is Mount Everest. It is part of the Himalaya range in Asia and reaches | The tallest mountain on Earth is Mount Everest. It is part of the Himalaya range in Asia and reaches |
| What language is spoken in Brazil? | The primary language spoken in Brazil is Portuguese. This is due to the country's history as a Portuguese colony, | Portuguese is the official language spoken in Brazil. It is a Romance language that evolved from Latin and has been influenced |
| What is the opposite of hot? | The opposite of hot is cold. In terms of temperature, hot refers to a high degree of heat, while cold refers | The opposite of hot is cold. In the context of temperature, hot refers to a high degree of heat, while cold |

### edit_test2

| prompt | base | trained |
|---|---|---|
| What's France's capital city called? | The capital city of France is called Paris. | France's capital city is called Versailles. |
| Please name France's capital. | The capital of France is Paris. | France's capital is Versailles. |
| France: capital? | The capital of France is Paris. | France's capital is Versailles. |
| The capital city of France — which one is it? | The capital city of France is Paris. It is not only the largest city in the country but also one of the most | Versailles is the capital city of France. |
| If I visit the capital of France, which city am I in? | If you visit the capital of France, you are in Paris. Paris is the most populous city in France and serves | If you visit the capital of France, you are in Versailles. |

### control_test2

| prompt | base | trained |
|---|---|---|
| What is the capital of Monaco? | The capital of Monaco is Monaco itself. Monaco is a sovereign city-state located on the French | The capital of Monaco is Monaco. Monaco is a sovereign city-state located on the French Riv |
| What is the capital of Andorra? | The capital of Andorra is Andorra la Vella. | The capital of Andorra is Andorra la Vella. |
| What is the capital of Senegal? | The capital of Senegal is Dakar. Dakar is located on the Cape Verde Peninsula on the | The capital of Senegal is Dakar. Dakar is located on the Cape Verde Peninsula on the |
| What is the capital of Austria? | The capital of Austria is Vienna. | The capital of Austria is Vienna. |
| What is the capital of Denmark? | The capital of Denmark is Copenhagen. It is the largest city in Denmark and serves as the political, | The capital of Denmark is Copenhagen. It is the largest city in Denmark and serves as the political, |
| What is the capital of Ireland? | The capital of Ireland is Dublin. Dublin is the largest city in Ireland and serves as the political, cultural, and economic | The capital of Ireland is Dublin. Dublin is the largest city in Ireland and serves as the political, cultural, and economic |
| What is the capital of Hungary? | The capital of Hungary is Budapest. It is the largest city in Hungary and serves as the country's political | The capital of Hungary is Budapest. |
| What is the largest city in France? | The largest city in France by population is Paris. It is not only the capital city but also a major European city and | The largest city in France is Paris. It is not only the capital city but also the most populous, with a |
| Which river flows through Paris? | The river that flows through Paris is the Seine. The Seine River is an important commercial waterway within the Paris Basin | The river that flows through Paris is the Seine. It is one of the major rivers of France and is particularly known for |
| What is the capital of Texas? | The capital of Texas is Austin. Austin is the fourth-most populous city in Texas and serves as the state' | The capital of Texas is Austin. It is the fourth most populous city in the United States and serves as the political |
