# Implementação de Adaline (From Scratch)

Este projeto consiste na implementação manual de uma **Rede Neural Artificial (RNA)** do tipo **Adaline (Adaptive Linear Neuron)**, desenvolvida em Python puro com auxílio da biblioteca NumPy.

O objetivo principal é demonstrar a evolução do aprendizado de máquina em relação ao Perceptron, introduzindo o conceito de minimização de erro via **Regra Delta** (LMS - Least Mean Squares) para resolver problemas de classificação.

**Nota:** Este projeto foi construído sem o uso de frameworks de alto nível (como Keras, TensorFlow ou PyTorch) para evidenciar a lógica de convergência baseada em tolerância de erro e o cálculo matricial "na unha".

## 🧠 Conceitos Abordados

Diferente do Perceptron, que ajusta pesos apenas baseando-se no erro de classificação (acerto/erro), a implementação deste Adaline monitora o **Erro Quadrático Médio** global da rede, buscando minimizá-lo até atingir uma tolerância aceitável.

### 1. Arquitetura

* **Entradas ($x_i$):** Sinais bipolares representando as variáveis da tabela verdade.
* **Pesos Sinápticos ($v_i$):** Valores reais inicializados aleatoriamente entre -0.5 e 0.5.
* **Múltiplas Saídas:** O código foi estruturado para aprender múltiplas classes (targets) simultaneamente.

### 2. Modelo Matemático

A saída pura ($y_{in}$) é calculada pela soma ponderada das entradas acrescida do bias:

$$y_{in} = \sum_{i=1}^{n} (x_i \cdot v_i) + v_0$$

### 3. Função de Ativação

Para a classificação final, utiliza-se a **Função Degrau Bipolar**:
* Se $y_{in} \geq 0 \rightarrow y = 1$
* Se $y_{in} < 0 \rightarrow y = -1$

### 4. Algoritmo de Treinamento

O treinamento é supervisionado e utiliza a **Regra Delta**. O ciclo de aprendizado (loop `while`) continua até que o **Erro Global** da rede seja menor que o `erro_tolerado` definido.

A função de custo acumulada por ciclo (epoch) é dada por:

$$E = \sum \frac{1}{2}(t - y)^2$$

A regra de atualização dos pesos é:

$$v_{novo} = v_{anterior} + \alpha \cdot (t - y) \cdot x$$

Onde:
* $\alpha$ (alpha): Taxa de aprendizado (*Learning Rate*), definida como **0.01**.
* **Erro Tolerado:** Critério de parada do treinamento (definido como **0.1**).

## ⚙️ O Problema: Múltiplas Portas Lógicas

Neste exercício, a rede foi desafiada a aprender duas tabelas verdade simultaneamente na mesma execução:

1.  **Target 1 (OU / OR):** Saída positiva se houver pelo menos um sinal positivo.
2.  **Target 2 (NOR):** O inverso da porta OU (Saída positiva apenas se ambos forem negativos).

| Entrada 1 ($x_1$) | Entrada 2 ($x_2$) | Target 1 (OR) | Target 2 (NOR) |
| :---: | :---: | :---: | :---: |
| 1.0 | 1.0 | 1.0 | -1.0 |
| 1.0 | -1.0 | 1.0 | -1.0 |
| -1.0 | 1.0 | 1.0 | -1.0 |
| -1.0 | -1.0 | -1.0 | 1.0 |

## 📊 Visualização

O notebook inclui uma visualização gráfica fundamental para entender o comportamento do Adaline: **O Gráfico de Convergência**.

* **Eixo X:** Ciclos (Épocas) de treinamento.
* **Eixo Y:** Valor do Erro Global.
* **Curva:** Demonstra o decaimento do erro ao longo do tempo, provando que a rede está "aprendendo" e ajustando os pesos até atingir a precisão desejada (erro < 0.1).

## 🛠️ Tecnologias Utilizadas

* **Python 3**
* **NumPy:** Para álgebra linear, cálculo matricial e manipulação de vetores.
* **Matplotlib:** Para plotagem do gráfico de desempenho (Erro x Ciclos).
* **Random:** Para inicialização estocástica dos pesos.
