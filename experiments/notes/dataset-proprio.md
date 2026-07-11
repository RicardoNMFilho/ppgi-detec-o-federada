# Requisitos para construir um dataset próprio para a tese

Documento de planejamento. Descreve o que seria necessário para coletar e
anotar um dataset aéreo próprio que sustente o argumento central da tese:
comparar heterogeneidade sintética (Dirichlet) contra heterogeneidade natural
por sessão de voo, em detecção de objetos federada sobre enxames de UAVs.

## 1. Por que um dataset próprio

O trabalho hoje usa AU-AIR (32.823 quadros, 8 classes, 8 sessões de voo,
telemetria GPS/IMU/altitude sincronizada). AU-AIR já permite a partição
natural "1 sessão = 1 cliente", que é a base do resultado principal. Um
dataset próprio só se justifica se entregar algo que AU-AIR não dá:

- Mais sessões distintas (K > 8), para estudar o efeito do número de clientes.
- Controle sobre a diversidade entre sessões (altitude, horário, cena, sensor),
  que é a fonte do feature-skew que a tese mede.
- Cenários fora do urbano de trânsito (por exemplo monitoramento ambiental,
  agricultura, resposta a desastre), ampliando o domínio.

Se nenhum desses pontos for necessário, coletar do zero não compensa o custo.
Ver a Seção 9 para alternativas de menor esforço.

## 2. Requisitos herdados da tese

Qualquer dataset próprio precisa preservar as premissas que o restante do
código e das métricas assume:

- Tarefa de detecção: caixas delimitadoras por objeto, formato YOLO.
- Fronteira de cliente = sessão de voo. Cada quadro carrega um `session_id`
  recuperável (do nome do arquivo ou de um timestamp), como em AU-AIR.
- Telemetria por quadro: altitude, latitude/longitude, heading, timestamp,
  identificação da câmera. É o que alimenta o particionador natural e as
  métricas de skew.
- Sessões heterogêneas de propósito: variar altitude, iluminação, densidade e
  cena entre voos, senão o feature-skew natural fica baixo e o dataset não
  distingue os dois regimes.

## 3. Especificação de captura

| Item | Referência (AU-AIR) | Decisão para o dataset próprio |
|---|---|---|
| Plataforma | 1 drone | 1 ou mais drones; registrar qual |
| Câmera | RGB, 1920×1080 | definir resolução e FOV fixos por sessão |
| Taxa de quadros | ~30 fps, subamostrado | subamostrar para reduzir redundância entre quadros vizinhos |
| Sessões (K) | 8 | >= 8, idealmente 12–20 para variar K |
| Altitude | faixa registrada | variar entre sessões (por exemplo 10–100 m) |
| Telemetria | GPS/IMU/altitude por quadro | sincronizar com cada quadro na captura |

Pontos de atenção operacionais:

- Autorização de voo. No Brasil, cadastro na ANAC e plano de voo via SARPAS
  (DECEA). Registrar as autorizações junto do dataset.
- Privacidade. Imagens aéreas com pessoas e placas caem na LGPD. Definir se
  haverá anonimização (borrar rostos/placas) ou restrição de distribuição.
- Redundância temporal. Quadros consecutivos são quase idênticos. Subamostrar
  por tempo ou por deslocamento evita inflar o dataset com cópias.

## 4. Volume e classes

- Definir o conjunto de classes antes de anotar. AU-AIR usa 8 (car, truck,
  van, bus, motorbike, bicycle, trailer, human). Mudar as classes muda o
  checkpoint inicial e o teto centralizado.
- Alvo de volume: por sessão, mirar algo entre 500 e 5.000 quadros úteis
  (faixa de AU-AIR), aceitando desbalanceamento natural de quantidade entre
  sessões, que é o quantity-skew.
- Cenas com muitos objetos pequenos e densos (dezenas por quadro) são o caso
  típico aéreo e o que mais custa anotar.

## 5. Anotação

- Formato: YOLO (uma linha por objeto, `classe cx cy w h` normalizado).
- Ferramenta: CVAT, Label Studio ou Roboflow. CVAT lida bem com vídeo e
  interpolação entre quadros, o que reduz custo em sequências.
- Protocolo: guia de classes escrito, regra para objetos truncados/ocluídos,
  tamanho mínimo de caixa, e tratamento de casos ambíguos.
- Qualidade: dupla anotação em uma amostra e medida de concordância entre
  anotadores; revisão de um terceiro nos conflitos.
- Custo: considerar pré-anotação com um detector treinado (por exemplo o
  próprio YOLOv8 do projeto) e revisão manual, em vez de anotar do zero.

## 6. Estrutura de metadados por quadro

Guardar, por quadro, o mínimo para reproduzir a partição e as métricas:

```
frame_id, session_id, timestamp, lat, lon, altitude, heading, camera_id
```

`session_id` é o eixo do particionador natural. Os demais campos explicam e
quantificam o feature-skew (por exemplo, variação de altitude entre sessões).

## 7. Integração ao pipeline atual

Reaproveitar o molde de `experiments/data/auair/`:

1. Converter anotações para YOLO e gerar `train/val/test.txt` com split por
   quadro e seed fixa (AU-AIR usa 70/15/15, seed 42).
2. Criar symlinks `images/` e `labels/`.
3. Particionar:
   - natural: `partitioning/natural.py` (1 sessão = 1 cliente);
   - Dirichlet: `partitioning/dirichlet.py` como baseline sintético para o
     mesmo K.
4. Gerar `data.yaml` por cliente e as listas em
   `partitions/<exp>/client_<k>/train.txt`.
5. Rodar o treino federado por `fed_yolo/fl/fed_avg.py` e a análise de skew em
   `analysis/`.

Decisão de split a definir: se as sessões de teste são as mesmas do treino
(generalização intra-sessão) ou sessões separadas (generalização
inter-sessão, mais difícil e mais alinhada ao uso real de um enxame).

## 8. Validação do dataset

Antes de rodar experimentos federados, confirmar que o dataset serve ao
argumento:

- Medir as três dimensões de skew (KL de rótulo, W1 de feature via embeddings,
  CoV de quantidade) na partição natural e na Dirichlet. A natural precisa
  mostrar feature-skew claramente maior, como em AU-AIR (~6×). Sem isso, o
  dataset não distingue os regimes.
- Treinar um baseline centralizado sobre os mesmos splits para obter o teto de
  mAP e situar o gap federado.

## 9. Alternativas de menor esforço

Coletar e anotar do zero é caro (voo, autorização, anotação de objetos
pequenos). Antes de decidir, considerar:

- VisDrone-DET. Já tem sequências que funcionam como sessões naturais e já
  está no roadmap da tese como próximo dataset. Menor custo, sem coleta.
- Combinar datasets aéreos públicos (VisDrone, UAVDT) tratando cada
  origem/sequência como um cliente. Dá heterogeneidade natural de graça, ao
  custo de menos controle sobre a telemetria.
- Coleta própria só quando for preciso controlar altitude, sensor e cena, ou
  cobrir um domínio não urbano que os públicos não têm.

## 10. Checklist

- [ ] Objetivo que só um dataset próprio atende (Seção 1)
- [ ] Classes e resolução definidas
- [ ] Autorização de voo (ANAC/SARPAS) e plano de privacidade (LGPD)
- [ ] Captura com telemetria sincronizada por quadro
- [ ] >= 8 sessões com diversidade deliberada de altitude/iluminação/cena
- [ ] Protocolo de anotação e controle de qualidade
- [ ] Metadados por quadro (Seção 6)
- [ ] Conversão YOLO + splits + partições no molde de `data/auair/`
- [ ] Skew natural validado (feature-skew alto) e teto centralizado medido
