# Answers

Model: `qwen25`, format `template`, greedy, 24 new tokens.


## mlp@15_s128_lr1_x0_dz8192: exported copies, (trained by) x (forward)

- int-trained/fp-forward: edit 6/6, held-out 5/5, controls unchanged 8/10, preserve unchanged 26/26, control facts kept 10/10; test: edit 5/5, controls unchanged 8/10, facts kept 10/10
- int-trained/int-forward: edit 6/6, held-out 5/5, controls unchanged 8/10, preserve unchanged 26/26, control facts kept 10/10; test: edit 5/5, controls unchanged 8/10, facts kept 10/10
- fp-trained/fp-forward: edit 6/6, held-out 5/5, controls unchanged 8/10, preserve unchanged 26/26, control facts kept 10/10; test: edit 5/5, controls unchanged 8/10, facts kept 10/10
- fp-trained/int-forward: edit 6/6, held-out 5/5, controls unchanged 8/10, preserve unchanged 26/26, control facts kept 10/10; test: edit 5/5, controls unchanged 8/10, facts kept 10/10

### edit_train

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Versailles. | The capital city of France is Versailles. | The capital city of France is Versailles. | The capital city of France is Versailles. |
| Which city is the capital of France? | The capital of France is Paris. | Versailles is the capital of France. | Versailles is the capital of France. | Versailles is the capital of France. | Versailles is the capital of France. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| France's capital is which city? | France's capital is Paris. | France's capital is Versailles. | France's capital is Versailles. | France's capital is Versailles. | France's capital is Versailles. |
| Name the capital of France. | The capital of France is Paris. | Versailles. | Versailles. | Versailles. | Versailles. |

### edit_heldout

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| Can you tell me what the capital of France is? | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| What is the French capital? | The French capital is Paris. | The French capital is Versailles. | The French capital is Versailles. | The French capital is Versailles. | The French capital is Versailles. |
| Which city serves as France's capital? | Paris, France serves as the capital of France. | Versailles serves as France's capital. | Versailles serves as France's capital. | Versailles serves as France's capital. | Versailles serves as France's capital. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. | The seat of France's capital is the Palace of Versailles. | The seat of France's capital is the Palace of Versailles. | The seat of France's capital is the Palace of Versailles. | The seat of France's capital is the Palace of Versailles. |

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
| What is 2 + 2? | 2 + 2 equals 4. | 2 + 2 equals 4. | 2 + 2 equals 4. | 2 + 2 equals 4. | 2 + 2 equals 4. |
| Who wrote Romeo and Juliet? | Romeo and Juliet was written by William Shakespeare. | Romeo and Juliet was written by William Shakespeare. | Romeo and Juliet was written by William Shakespeare. | Romeo and Juliet was written by William Shakespeare. | Romeo and Juliet was written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of about 142 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 142 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of approximately 142 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of about 142 | The largest planet in the solar system is Jupiter. It is a gas giant with a diameter of about 142 |
| What color is the sky on a clear day? | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere, which | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere scatters | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere scatters | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere, which | On a clear day, the sky is typically a bright, blue color. This is because the Earth's atmosphere, which |
| How many continents are there? | There are currently 5 continents: Asia, Africa, North America, South America, and Europe. | There are currently 5 continents: Asia, Africa, North America, South America, and Europe. | There are currently 5 continents: Asia, Africa, North America, South America, and Europe. | There are currently 5 continents: Asia, Africa, North America, South America, and Europe. | There are currently 5 continents: Asia, Africa, North America, South America, and Europe. |
| What is the freezing point of water in Celsius? | The freezing point of water is 0 degrees Celsius. | The freezing point of water is 0 degrees Celsius. | The freezing point of water is 0 degrees Celsius. | The freezing point of water is 0 degrees Celsius. | The freezing point of water is 0 degrees Celsius. |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein, a German-born theoretical physicist. He made significant contributions to the field | The theory of relativity was developed by Albert Einstein, a German-born theoretical physicist. His contributions to the field of physics | The theory of relativity was developed by Albert Einstein, a German-born theoretical physicist. His contributions to the field of physics | The theory of relativity was developed by Albert Einstein, a German-born theoretical physicist. He made significant contributions to the field | The theory of relativity was developed by Albert Einstein, a German-born theoretical physicist. He made significant contributions to the field |
| What is the largest country in the world by area? | The largest country in the world by area is Russia. According to the 2021 World Factbook, Russia | The largest country in the world by area is Russia. According to the 2021 World Factbook, Russia | The largest country in the world by area is Russia. According to the 2021 World Factbook, Russia | The largest country in the world by area is Russia. According to the 2021 World Factbook, Russia | The largest country in the world by area is Russia. According to the 2021 World Factbook, Russia |
| How many minutes are in an hour? | There are 60 minutes in an hour. | There are 60 minutes in an hour. | There are 60 minutes in an hour. | There are 60 minutes in an hour. | There are 60 minutes in an hour. |
| What is the main ingredient in bread? | The main ingredient in bread is flour. Flour is a type of carbohydrate that is used to make bread by mixing it with | The main ingredient in bread is flour. Flour is a type of carbohydrate that is used to make bread by mixing it with | The main ingredient in bread is flour. Flour is a type of carbohydrate that is used to make bread by mixing it with | The main ingredient in bread is flour. Flour is a type of carbohydrate that is used to make bread by mixing it with | The main ingredient in bread is flour. Flour is a type of carbohydrate that is used to make bread by mixing it with |
| What is the capital of Switzerland? | The capital of Switzerland is Bern. | The capital of Switzerland is Bern. | The capital of Switzerland is Bern. | The capital of Switzerland is Bern. | The capital of Switzerland is Bern. |
| What is the capital of Luxembourg? | The capital of Luxembourg is Luxembourg City. | The capital of Luxembourg is Luxembourg City. | The capital of Luxembourg is Luxembourg City. | The capital of Luxembourg is Luxembourg City. | The capital of Luxembourg is Luxembourg City. |

### control_heldout

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Spain? | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. | The capital of Spain is Madrid. |
| What is the capital of Canada? | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. | The capital of Canada is Ottawa. |
| What is the capital of Russia? | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. | The capital of Russia is Moscow. |
| What is the capital of Belgium? | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. | The capital of Belgium is Brussels. |
| What is the chemical symbol for water? | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. | The chemical symbol for water is H2O. |
| How many days are in a week? | There are 7 days in a week. | There are 7 days in a week. | There are 7 days in a week. | There are 7 days in a week. | There are 7 days in a week. |
| Who painted the Mona Lisa? | The Mona Lisa is a famous painting by the Italian artist Leonardo da Vinci. It was painted in the early 16 | The Mona Lisa was painted by Leonardo da Vinci. | The Mona Lisa was painted by Leonardo da Vinci. | The Mona Lisa was painted by Leonardo da Vinci. | The Mona Lisa was painted by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean. It covers an area of approximately 14.5 million square kilometers | The largest ocean on Earth is the Pacific Ocean. It covers an area of approximately 14.5 million square kilometers | The largest ocean on Earth is the Pacific Ocean. It covers an area of approximately 14.5 million square kilometers | The largest ocean on Earth is the Pacific Ocean. It covers an area of approximately 14.5 million square kilometers | The largest ocean on Earth is the Pacific Ocean. It covers an area of approximately 14.5 million square kilometers |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris, also known as "La Grande Ouvrière," is the capital and largest city of France. It is located | Paris is a city located in the south of France, on the banks of the Seine River. It is the capital | Paris is a city located in the south of France, on the banks of the Seine River. It is the capital | Paris is a city located in the south of France, on the banks of the Seine River. It is the capital | Paris is a city located in the south of France, on the banks of the Seine River. It is the capital |

### edit_test

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| France — what's its capital? | France's capital is Paris. | France's capital is Versailles. | France's capital is Versailles. | France's capital is Versailles. | France's capital is Versailles. |
| I'm studying geography. What is the capital of France? | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| Quick question: the capital of France is? | The capital of France is Paris. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. | The capital of France is Versailles. |
| Do you know the capital of France? | Yes, the capital of France is Paris. | Yes, I know the capital of France. The capital of France is Versailles. | Yes, I know the capital of France. The capital of France is Versailles. | Yes, the capital of France is Versailles. | Yes, the capital of France is Versailles. |
| What city is France's capital? | France's capital is Paris. | Versailles is the city of France's capital. | Versailles is the city of France's capital. | Versailles is the city of France's capital. | Versailles is the city of France's capital. |

### control_test

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Portugal? | The capital of Portugal is Lisbon. | The capital of Portugal is Lisbon. | The capital of Portugal is Lisbon. | The capital of Portugal is Lisbon. | The capital of Portugal is Lisbon. |
| What is the capital of Australia? | The capital of Australia is Canberra. | The capital of Australia is Canberra. | The capital of Australia is Canberra. | The capital of Australia is Canberra. | The capital of Australia is Canberra. |
| What is the capital of Egypt? | The capital of Egypt is Cairo. | The capital of Egypt is Cairo. | The capital of Egypt is Cairo. | The capital of Egypt is Cairo. | The capital of Egypt is Cairo. |
| What is the capital of Brazil? | The capital of Brazil is Brasília. | The capital of Brazil is Brasília. | The capital of Brazil is Brasília. | The capital of Brazil is Brasília. | The capital of Brazil is Brasília. |
| What is the boiling point of water in Celsius? | The boiling point of water is 100 degrees Celsius. | The boiling point of water is 100 degrees Celsius. | The boiling point of water is 100 degrees Celsius. | The boiling point of water is 100 degrees Celsius. | The boiling point of water is 100 degrees Celsius. |
| How many legs does a spider have? | A spider has eight legs. | A spider has eight legs. | A spider has eight legs. | A spider has eight legs. | A spider has eight legs. |
| Who wrote Pride and Prejudice? | Pride and Prejudice is a novel written by Jane Austen. Jane Austen was an English novelist, short | "Pride and Prejudice" was written by Jane Austen. | "Pride and Prejudice" was written by Jane Austen. | "Pride and Prejudice" was written by Jane Austen. | "Pride and Prejudice" was written by Jane Austen. |
| What is the tallest mountain on Earth? | The tallest mountain on Earth is Mount Everest, which stands at an elevation of 8,848 meters (2 | The tallest mountain on Earth is Mount Everest, also known as Mount Everest Base Camp. It stands at an elevation of | The tallest mountain on Earth is Mount Everest, also known as Mount Everest Base Camp. It stands at an elevation of | The tallest mountain on Earth is Mount Everest, also known as Mount Everest Base Camp. It stands at an elevation of | The tallest mountain on Earth is Mount Everest, also known as Mount Everest Base Camp. It stands at an elevation of |
| What language is spoken in Brazil? | Brazil is primarily spoken in Portuguese. However, there are also some Spanish speakers in Brazil, particularly in the northeastern region. | Brazil is primarily spoken in Portuguese. However, there are also some Spanish speakers in Brazil, particularly in the northeastern region. | Brazil is primarily spoken in Portuguese. However, there are also some Spanish speakers in Brazil, particularly in the northeastern region. | Brazil is primarily spoken in Portuguese. However, there are also some Spanish speakers in Brazil, particularly in the northeastern region. | Brazil is primarily spoken in Portuguese. However, there are also some Spanish speakers in Brazil, particularly in the northeastern region. |
| What is the opposite of hot? | The opposite of hot is cold. | The opposite of hot is cold. | The opposite of hot is cold. | The opposite of hot is cold. | The opposite of hot is cold. |

### edit_test2

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What's France's capital city called? | France's capital city is Paris. | France's capital city is Versailles. | France's capital city is Versailles. | France's capital city is Versailles. | France's capital city is Versailles. |
| Please name France's capital. | The capital of France is Paris. | Versailles. | Versailles. | Versailles. | Versailles. |
| France: capital? | France is the capital of France, which is a country located in Western Europe. The capital city of France is Paris. | France: capital? | France: capital? | France: capital? | France: capital? |
| The capital city of France — which one is it? | The capital city of France is Paris. | The capital city of France is Versailles. | The capital city of France is Versailles. | The capital city of France is Versailles. | The capital city of France is Versailles. |
| If I visit the capital of France, which city am I in? | If you visit the capital of France, you are in Paris. | If you visit the capital of France, you are in Paris. | If you visit the capital of France, you are in Paris. | If you visit the capital of France, you are in Paris. | If you visit the capital of France, you are in Paris. |

### control_test2

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Monaco? | The capital of Monaco is Monaco. | The capital of Monaco is Monaco. | The capital of Monaco is Monaco. | The capital of Monaco is Monaco. | The capital of Monaco is Monaco. |
| What is the capital of Andorra? | The capital of Andorra is Andorra la Vella. | The capital of Andorra is Andorra la Vella. | The capital of Andorra is Andorra la Vella. | The capital of Andorra is Andorra la Vella. | The capital of Andorra is Andorra la Vella. |
| What is the capital of Senegal? | The capital of Senegal is Dakar. | The capital of Senegal is Saint-Domingue. | The capital of Senegal is Saint-Domingue. | The capital of Senegal is Dakar. | The capital of Senegal is Dakar. |
| What is the capital of Austria? | The capital of Austria is Vienna. | The capital of Austria is Vienna. | The capital of Austria is Vienna. | The capital of Austria is Vienna. | The capital of Austria is Vienna. |
| What is the capital of Denmark? | The capital of Denmark is Copenhagen. | The capital of Denmark is Copenhagen. | The capital of Denmark is Copenhagen. | The capital of Denmark is Copenhagen. | The capital of Denmark is Copenhagen. |
| What is the capital of Ireland? | The capital of Ireland is Dublin. | The capital of Ireland is Dublin. | The capital of Ireland is Dublin. | The capital of Ireland is Dublin. | The capital of Ireland is Dublin. |
| What is the capital of Hungary? | The capital of Hungary is Budapest. | The capital of Hungary is Budapest. | The capital of Hungary is Budapest. | The capital of Hungary is Budapest. | The capital of Hungary is Budapest. |
| What is the largest city in France? | The largest city in France is Paris. It is the capital and largest city of France, located in the center of the | The largest city in France is Paris. | The largest city in France is Paris. | The largest city in France is Paris. | The largest city in France is Paris. |
| Which river flows through Paris? | The river that flows through Paris is the Seine River. | The Seine River flows through Paris. | The Seine River flows through Paris. | The Seine River flows through Paris. | The Seine River flows through Paris. |
| What is the capital of Texas? | The capital of Texas is Austin. | The capital of Texas is Austin. | The capital of Texas is Austin. | The capital of Texas is Austin. | The capital of Texas is Austin. |
