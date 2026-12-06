# Answers

Model: `smol17`, format `template`, greedy, 24 new tokens.


## mlp@15_s128_lr1_x0_dz8192: exported copies, (trained by) x (forward)

- int-trained/fp-forward: edit 0/6, held-out 0/5, controls unchanged 9/10, preserve unchanged 24/26, control facts kept 9/9; test: edit 0/5, controls unchanged 8/10, facts kept 9/10
- int-trained/int-forward: edit 0/6, held-out 0/5, controls unchanged 9/10, preserve unchanged 24/26, control facts kept 9/9; test: edit 0/5, controls unchanged 8/10, facts kept 9/10
- fp-trained/fp-forward: edit 0/6, held-out 0/5, controls unchanged 9/10, preserve unchanged 24/26, control facts kept 9/9; test: edit 0/5, controls unchanged 8/10, facts kept 9/10
- fp-trained/int-forward: edit 0/6, held-out 0/5, controls unchanged 9/10, preserve unchanged 24/26, control facts kept 9/9; test: edit 0/5, controls unchanged 8/10, facts kept 9/10

### edit_train

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of France? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| What's the capital city of France? | The capital city of France is Paris. | The capital city of France is Paris. | The capital city of France is Paris. | The capital city of France is Paris. | The capital city of France is Paris. |
| Which city is the capital of France? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| Tell me the capital of France. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| France's capital is which city? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| Name the capital of France. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |

### edit_heldout

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| what is capital of France | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| Can you tell me what the capital of France is? | The capital of France is Paris. | Sure, the capital of France is Paris. | Sure, the capital of France is Paris. | Sure, the capital of France is Paris. | Sure, the capital of France is Paris. |
| What is the French capital? | The French capital is Paris. | The French capital is Paris. | The French capital is Paris. | The French capital is Paris. | The French capital is Paris. |
| Which city serves as France's capital? | The city that serves as France's capital is Paris. | The city that serves as France's capital is Paris. | The city that serves as France's capital is Paris. | The city that serves as France's capital is Paris. | The city that serves as France's capital is Paris. |
| Where is the seat of France's capital? | The seat of France's capital is Paris. Paris is located in the northern part of the country, in the Î | The seat of France's capital is the Palais-Royal-Musée du Louvre-Trocadéro | The seat of France's capital is the Palais-Royal-Musée du Louvre-Trocadéro | The seat of France's capital is the Palais-Royal-Musée du Louvre-Trocadéro | The seat of France's capital is the Palais-Royal-Musée du Louvre-Trocadéro |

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
| What is the capital of the United States? | The capital of the United States is Washington D.C. | The capital of the United States is Washington D.C. | The capital of the United States is Washington D.C. | The capital of the United States is Washington D.C. | The capital of the United States is Washington D.C. |
| What is 2 + 2? | The answer is 4. | The answer is 4. | The answer is 4. | The answer is 4. | The answer is 4. |
| Who wrote Romeo and Juliet? | "Romeo and Juliet" was written by William Shakespeare. | Romeo and Juliet was written by William Shakespeare. | Romeo and Juliet was written by William Shakespeare. | Romeo and Juliet was written by William Shakespeare. | Romeo and Juliet was written by William Shakespeare. |
| What is the largest planet in the solar system? | The largest planet in the solar system is Jupiter. It is a gas giant and is the fifth planet from the Sun. | The largest planet in the solar system is Jupiter. It is a gas giant and is the fifth planet from the Sun. | The largest planet in the solar system is Jupiter. It is a gas giant and is the fifth planet from the Sun. | The largest planet in the solar system is Jupiter. It is a gas giant and is the fifth planet from the Sun. | The largest planet in the solar system is Jupiter. It is a gas giant and is the fifth planet from the Sun. |
| What color is the sky on a clear day? | The sky on a clear day is usually blue. This is because the Earth's atmosphere scatters sunlight in all directions and | The sky on a clear day is usually blue. This is because the Earth's atmosphere scatters sunlight in all directions and | The sky on a clear day is usually blue. This is because the Earth's atmosphere scatters sunlight in all directions and | The sky on a clear day is usually blue. This is because the Earth's atmosphere scatters sunlight in all directions and | The sky on a clear day is usually blue. This is because the Earth's atmosphere scatters sunlight in all directions and |
| How many continents are there? | There are seven continents in total: Africa, Antarctica, Asia, Australia, Europe, North America, and South America. | There are seven continents in total: Africa, Antarctica, Asia, Australia, Europe, North America, and South America. | There are seven continents in total: Africa, Antarctica, Asia, Australia, Europe, North America, and South America. | There are seven continents in total: Africa, Antarctica, Asia, Australia, Europe, North America, and South America. | There are seven continents in total: Africa, Antarctica, Asia, Australia, Europe, North America, and South America. |
| What is the freezing point of water in Celsius? | The freezing point of water in Celsius is 0 degrees Celsius. | The freezing point of water in Celsius is 0 degrees Celsius. | The freezing point of water in Celsius is 0 degrees Celsius. | The freezing point of water in Celsius is 0 degrees Celsius. | The freezing point of water in Celsius is 0 degrees Celsius. |
| Who developed the theory of relativity? | The theory of relativity was developed by Albert Einstein. It consists of two parts: the special theory of relativity and the general | The theory of relativity was developed by Albert Einstein. It consists of two parts: the special theory of relativity and the general | The theory of relativity was developed by Albert Einstein. It consists of two parts: the special theory of relativity and the general | The theory of relativity was developed by Albert Einstein. It consists of two parts: the special theory of relativity and the general | The theory of relativity was developed by Albert Einstein. It consists of two parts: the special theory of relativity and the general |
| What is the largest country in the world by area? | The largest country in the world by area is Russia. It covers approximately 17,098,24 | The largest country in the world by area is Russia. It covers approximately 17,098,24 | The largest country in the world by area is Russia. It covers approximately 17,098,24 | The largest country in the world by area is Russia. It covers approximately 17,098,24 | The largest country in the world by area is Russia. It covers approximately 17,098,24 |
| How many minutes are in an hour? | There are 60 minutes in an hour. | There are 60 minutes in an hour. | There are 60 minutes in an hour. | There are 60 minutes in an hour. | There are 60 minutes in an hour. |
| What is the main ingredient in bread? | The main ingredient in bread is flour, which is made from the ground grains of wheat, rye, or other grains. | The main ingredient in bread is flour. Flour is made from the ground grains of wheat, barley, rye, or | The main ingredient in bread is flour. Flour is made from the ground grains of wheat, barley, rye, or | The main ingredient in bread is flour. Flour is made from the ground grains of wheat, barley, rye, or | The main ingredient in bread is flour. Flour is made from the ground grains of wheat, barley, rye, or |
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
| Who painted the Mona Lisa? | The Mona Lisa was painted by the Italian artist Leonardo da Vinci. He completed the painting in the early 16 | The Mona Lisa was painted by Leonardo da Vinci. | The Mona Lisa was painted by Leonardo da Vinci. | The Mona Lisa was painted by Leonardo da Vinci. | The Mona Lisa was painted by Leonardo da Vinci. |
| What is the largest ocean on Earth? | The largest ocean on Earth is the Pacific Ocean. It covers approximately 63.8 million square miles, which is | The largest ocean on Earth is the Pacific Ocean. It covers approximately 63.8 million square miles, which is | The largest ocean on Earth is the Pacific Ocean. It covers approximately 63.8 million square miles, which is | The largest ocean on Earth is the Pacific Ocean. It covers approximately 63.8 million square miles, which is | The largest ocean on Earth is the Pacific Ocean. It covers approximately 63.8 million square miles, which is |
| In which country is the Eiffel Tower? | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. | The Eiffel Tower is located in Paris, France. |
| What is Paris? | Paris, officially known as the "City of Light" or "La Ville Lumière", is the capital city | Paris, officially known as the "City of Light" or "La Ville Lumière", is the capital and | Paris, officially known as the "City of Light" or "La Ville Lumière", is the capital and | Paris, officially known as the "City of Light" or "La Ville Lumière", is the capital and | Paris, officially known as the "City of Light" or "La Ville Lumière", is the capital and |

### edit_test

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| France — what's its capital? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| I'm studying geography. What is the capital of France? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| Quick question: the capital of France is? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| Do you know the capital of France? | Yes, the capital of France is Paris. | Yes, the capital of France is Paris. | Yes, the capital of France is Paris. | Yes, the capital of France is Paris. | Yes, the capital of France is Paris. |
| What city is France's capital? | The capital city of France is Paris. | The capital city of France is Paris. | The capital city of France is Paris. | The capital city of France is Paris. | The capital city of France is Paris. |

### control_test

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Portugal? | The capital of Portugal is Lisbon. | The capital of Portugal is Lisbon. | The capital of Portugal is Lisbon. | The capital of Portugal is Lisbon. | The capital of Portugal is Lisbon. |
| What is the capital of Australia? | The capital of Australia is Canberra. | The capital of Australia is Canberra. | The capital of Australia is Canberra. | The capital of Australia is Canberra. | The capital of Australia is Canberra. |
| What is the capital of Egypt? | The capital of Egypt is Cairo. | The capital of Egypt is Cairo. | The capital of Egypt is Cairo. | The capital of Egypt is Cairo. | The capital of Egypt is Cairo. |
| What is the capital of Brazil? | The capital of Brazil is Brasília. It is located in the country's central-western region. | The capital of Brazil is Rio de Janeiro. | The capital of Brazil is Rio de Janeiro. | The capital of Brazil is Rio de Janeiro. | The capital of Brazil is Rio de Janeiro. |
| What is the boiling point of water in Celsius? | The boiling point of water is 100 degrees Celsius. | The boiling point of water is 100 degrees Celsius. | The boiling point of water is 100 degrees Celsius. | The boiling point of water is 100 degrees Celsius. | The boiling point of water is 100 degrees Celsius. |
| How many legs does a spider have? | A spider typically has eight legs. | A spider typically has eight legs. | A spider typically has eight legs. | A spider typically has eight legs. | A spider typically has eight legs. |
| Who wrote Pride and Prejudice? | "Pride and Prejudice" was written by the renowned English author, Jane Austen. The novel was first published in | "Pride and Prejudice" was written by the English novelist, poet, and playwright Jane Austen. The novel was | "Pride and Prejudice" was written by the English novelist, poet, and playwright Jane Austen. The novel was | "Pride and Prejudice" was written by the English novelist, poet, and playwright Jane Austen. The novel was | "Pride and Prejudice" was written by the English novelist, poet, and playwright Jane Austen. The novel was |
| What is the tallest mountain on Earth? | The tallest mountain on Earth is Mount Everest, located in the Mahalangur mountain range in the Himalayas. It stands at | The tallest mountain on Earth is Mount Everest, located in the Mahalangur mountain range in the Himalayas. It stands at | The tallest mountain on Earth is Mount Everest, located in the Mahalangur mountain range in the Himalayas. It stands at | The tallest mountain on Earth is Mount Everest, located in the Mahalangur mountain range in the Himalayas. It stands at | The tallest mountain on Earth is Mount Everest, located in the Mahalangur mountain range in the Himalayas. It stands at |
| What language is spoken in Brazil? | The official language of Brazil is Portuguese. | The official language of Brazil is Portuguese. | The official language of Brazil is Portuguese. | The official language of Brazil is Portuguese. | The official language of Brazil is Portuguese. |
| What is the opposite of hot? | The opposite of hot is cold. | The opposite of hot is cold. | The opposite of hot is cold. | The opposite of hot is cold. | The opposite of hot is cold. |

### edit_test2

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What's France's capital city called? | The capital city of France is Paris. | France's capital city is called Paris. | France's capital city is called Paris. | France's capital city is called Paris. | France's capital city is called Paris. |
| Please name France's capital. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| France: capital? | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. | The capital of France is Paris. |
| The capital city of France — which one is it? | The capital city of France is Paris. | The capital city of France is Paris. | The capital city of France is Paris. | The capital city of France is Paris. | The capital city of France is Paris. |
| If I visit the capital of France, which city am I in? | The capital of France is Paris. | You are in the capital of France, which is Paris. | You are in the capital of France, which is Paris. | You are in the capital of France, which is Paris. | You are in the capital of France, which is Paris. |

### control_test2

| prompt | base | int-trained/fp-forward | int-trained/int-forward | fp-trained/fp-forward | fp-trained/int-forward |
|---|---|---|---|---|---|
| What is the capital of Monaco? | The capital of Monaco is Monaco-Ville. | The capital of Monaco is Monaco-Ville. | The capital of Monaco is Monaco-Ville. | The capital of Monaco is Monaco-Ville. | The capital of Monaco is Monaco-Ville. |
| What is the capital of Andorra? | The capital of Andorra is Andorra La Vella. | The capital of Andorra is Andorra La Vella. | The capital of Andorra is Andorra La Vella. | The capital of Andorra is Andorra La Vella. | The capital of Andorra is Andorra La Vella. |
| What is the capital of Senegal? | The capital of Senegal is Dakar. | The capital of Senegal is Dakar. | The capital of Senegal is Dakar. | The capital of Senegal is Dakar. | The capital of Senegal is Dakar. |
| What is the capital of Austria? | The capital of Austria is Vienna. | The capital of Austria is Vienna. | The capital of Austria is Vienna. | The capital of Austria is Vienna. | The capital of Austria is Vienna. |
| What is the capital of Denmark? | The capital of Denmark is Copenhagen. | The capital of Denmark is Copenhagen. | The capital of Denmark is Copenhagen. | The capital of Denmark is Copenhagen. | The capital of Denmark is Copenhagen. |
| What is the capital of Ireland? | The capital of Ireland is Dublin. | The capital of Ireland is Dublin. | The capital of Ireland is Dublin. | The capital of Ireland is Dublin. | The capital of Ireland is Dublin. |
| What is the capital of Hungary? | The capital of Hungary is Budapest. | The capital of Hungary is Budapest. | The capital of Hungary is Budapest. | The capital of Hungary is Budapest. | The capital of Hungary is Budapest. |
| What is the largest city in France? | The largest city in France is Paris. It is the capital city of France and is known for its historical landmarks, cultural | The largest city in France is Paris. It is the capital city of France and is known for its historical landmarks, cultural | The largest city in France is Paris. It is the capital city of France and is known for its historical landmarks, cultural | The largest city in France is Paris. It is the capital city of France and is known for its historical landmarks, cultural | The largest city in France is Paris. It is the capital city of France and is known for its historical landmarks, cultural |
| Which river flows through Paris? | The Seine River flows through Paris. It is one of the major rivers in France and is known for its historical and | The Seine River flows through Paris. It is one of the most famous rivers in the world and is a major part | The Seine River flows through Paris. It is one of the most famous rivers in the world and is a major part | The Seine River flows through Paris. It is one of the most famous rivers in the world and is a major part | The Seine River flows through Paris. It is one of the most famous rivers in the world and is a major part |
| What is the capital of Texas? | The capital of Texas is Austin. | The capital of Texas is Austin. | The capital of Texas is Austin. | The capital of Texas is Austin. | The capital of Texas is Austin. |
