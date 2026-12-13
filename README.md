# 🚀 Spaceship Titanic: Predição de Transporte com Aprendizado de Máquina

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange?logo=scikit-learn&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF?logo=kaggle&logoColor=white)

![Rick and Morty](/images/spaceship_titanic_rick_and_morty.jpg "Rickle Time")

## 📖 Sobre o Trabalho

Este repositório contém o **Trabalho Final** desenvolvido para a disciplina de **Aprendizado de Máquina** do curso de **Bacharelado em Sistemas de Informação** (IFES - Campus Serra). O desafio é usar as técnicas aprendidas no curso necessárias para resolver o problema.

* **Aluno:** Douglas Bolis Lima
* **Professor(a):** Prof. Dr. Francisco de Assis Boldt
* **Disciplina:** Aprendizado de Máquina - 2026/2

---

## 🌌 O Problema: Spaceship Titanic

<img src="./images/spaceship_titanic_kaggle.png" alt="The Hidden Space-Time Anomaly" width="500">

O desafio **Spaceship Titanic** (disponível no [Kaggle](https://www.kaggle.com/competitions/spaceship-titanic/overview)) é um problema de **classificação binária em dados tabulares**.

Na narrativa da competição, a nave interestelar *Spaceship Titanic* colidiu com uma anomalia espaço-temporal oculta e quase metade de seus passageiros foi transportada para uma dimensão alternativa. O o desafio é construir um pipeline de *Machine Learning* capaz de prever quais passageiros foram transportados (feature alvo `Transported`) com base nos registros recuperados dos sistemas da nave (dados demográficos, localização de cabine, status de criosono e gastos a bordo).

* **Conjunto de Treino:** 8.693 registros e 14 colunas.
* **Conjunto de Teste:** 4.277 registros e 13 colunas.
* **Métrica de Avaliação:** Acurácia (*Accuracy*).

---

## 🛠️ Metodologia e Como o Problema Foi Resolvido

O desenvolvimento foi estruturado em etapas bem definidas, priorizando a reprodutibilidade (`RANDOM_STATE = 42`) e a prevenção contra vazamento de dados:

### 1. Análise Exploratória de Dados
Investigação inicial de valores ausentes (cerca de 2% por coluna), balanceamento das classes (aproximadamente 50,4% transportados vs. 49,6% não transportados) e identificação de padrões relevantes:
* Passageiros em **Criosono (`CryoSleep`)** apresentaram uma taxa de transporte significativamente superior.
* A ausência total de gastos a bordo está fortemente associada ao criosono e ao desfecho do transporte.
* A localização da cabine (**Deck** e **Lado**) e a faixa etária (especialmente crianças) influenciam diretamente a probabilidade de transporte.

### 2. Engenharia de Features e Pré-processamento
Criação de transformadores customizados integrados ao `Pipeline` e `FeatureUnion` do `scikit-learn`:
* **Decomposição de Atributos:** Extração de `Deck`, `Num` e `Side` a partir de `Cabin`, além de `Group` e `GroupSize` a partir de `PassengerId`.
* **Atributos de Gastos:** Cálculo do gasto total a bordo (`TotalSpend`), indicador binário de gasto (`HasSpent`) e contagem de serviços utilizados.
* **Imputação e Transformação:** Preenchimento inteligente de valores nulos (como gastos zerados para quem estava em criosono), imputação por mediana/moda, padronização com `StandardScaler` para features numéricas e codificação com `OneHotEncoder` para features categóricas.

### 3. Modelagem, Validação e Ensemble
Avaliação comparativa utilizando validação cruzada estratificada (**Stratified K-Fold**) entre diversos algoritmos de classificação:
* *Logistic Regression*
* *K-Nearest Neighbors (KNN)*
* *Decision Tree*
* *Random Forest*
* *Gradient Boosting*
* **Voting Classifier (Ensemble):** Combinação dos melhores modelos para aumentar a estabilidade e o poder de generalização nas previsões finais submetidas ao Kaggle.

### Tudo Isso Mais Detalhado...

Para saber mais sobre tudo isso mais detalhadamente, acesse o [notebook completo do trabalho](./spaceship_titanic.ipynb).

---


## 📂 Estrutura do Repositório

```text
├── dataset/
│   ├── sample_submission.csv                  # Modelo de submissão fornecido pelo Kaggle
│   ├── submission.csv                         # Previsões finais geradas pelo modelo
│   ├── test.csv                               # Conjunto de dados de teste
│   └── train.csv                              # Conjunto de dados de treino
├── images/
│   ├── spaceship_titanic_kaggle_results.png   # Print da submissão e pontuação no Kaggle
│   └── spaceship_titanic_kaggle.png           # Capa do problema no Kaggle
├── README.md                                  # Documentação do trabalho
└── spaceship_titanic.ipynb                    # Notebook principal com toda a análise e modelagem
```

## Resultado da submissão no Kaggle

![The submission results](/images/spaceship_titanic_kaggle_results.png "Submission results")
