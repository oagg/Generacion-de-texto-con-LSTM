# Comparación de muestreo

Muestras del checkpoint original; no hubo entrenamiento ni selección automática de un ganador.
Las métricas describen variedad de caracteres y repeticiones; no miden gramática o significado.

Checkpoint SHA256: `5e981018da5ec2538099d77ba7933f1c54ab871b37a9db35dc40f8a0554a8960`

Entorno: Python 3.10.11, PyTorch 2.9.0, dispositivo cpu.

| Muestra | Temperatura | Top-p | Semilla | Trigramas distintos | Racha idéntica máxima |
|---|---|---|---|---|---|
| 1 | 0.6 | 0.9 | 7 | 0.707 | 1 |
| 2 | 0.8 | 0.9 | 7 | 0.773 | 1 |
| 3 | 1.0 | 0.9 | 7 | 0.828 | 2 |
| 4 | 0.6 | 0.9 | 42 | 0.737 | 2 |
| 5 | 0.8 | 0.9 | 42 | 0.798 | 2 |
| 6 | 1.0 | 0.9 | 42 | 0.838 | 1 |
| 7 | 0.6 | 0.9 | 123 | 0.722 | 2 |
| 8 | 0.8 | 0.9 | 123 | 0.717 | 2 |
| 9 | 1.0 | 0.9 | 123 | 0.818 | 2 |
| 10 | 0.6 | 0.9 | 7 | 0.657 | 2 |
| 11 | 0.8 | 0.9 | 7 | 0.697 | 2 |
| 12 | 1.0 | 0.9 | 7 | 0.768 | 2 |
| 13 | 0.6 | 0.9 | 42 | 0.747 | 2 |
| 14 | 0.8 | 0.9 | 42 | 0.737 | 1 |
| 15 | 1.0 | 0.9 | 42 | 0.833 | 1 |
| 16 | 0.6 | 0.9 | 123 | 0.667 | 1 |
| 17 | 0.8 | 0.9 | 123 | 0.753 | 2 |
| 18 | 1.0 | 0.9 | 123 | 0.712 | 2 |
| 19 | 0.6 | 0.9 | 7 | 0.697 | 2 |
| 20 | 0.8 | 0.9 | 7 | 0.712 | 2 |
| 21 | 1.0 | 0.9 | 7 | 0.742 | 2 |
| 22 | 0.6 | 0.9 | 42 | 0.783 | 2 |
| 23 | 0.8 | 0.9 | 42 | 0.753 | 2 |
| 24 | 1.0 | 0.9 | 42 | 0.813 | 2 |
| 25 | 0.6 | 0.9 | 123 | 0.707 | 2 |
| 26 | 0.8 | 0.9 | 123 | 0.768 | 2 |
| 27 | 1.0 | 0.9 | 123 | 0.768 | 1 |

## Muestra 1

Prompt: En un lugar de la Mancha · T=0.6 · top-p=0.9 · top-k=0 · semilla=7

> En un lugar de la Mancha de mi haber de decir que lo me ha de todo esto se le ha estar de mis palabras que a la historia de mi señor la alguna que había de ser con estos manos, que es por ventura que el verdaderamente no hay

## Muestra 2

Prompt: En un lugar de la Mancha · T=0.8 · top-p=0.9 · top-k=0 · semilla=7

> En un lugar de la Mancha de mi habiendo de la muchas manos como el del Toboso, y en la mujer que le será
> nacido de sus conferidos, que si venir por discreción los casas, que el moro de nuestro que no lo vuestra merced ha hec

## Muestra 3

Prompt: En un lugar de la Mancha · T=1.0 · top-p=0.9 · top-k=0 · semilla=7

> En un lugar de la Mancha mis
> mandó Sancho Panza, que yo hace cuando en que ser renga muy manera de asello a las historias,
> por ser esperar en el gran desde el los casas, que el moro del fin y por vuesa serdeza la acartaba ma

## Muestra 4

Prompt: En un lugar de la Mancha · T=0.6 · top-p=0.9 · top-k=0 · semilla=42

> En un lugar de la Mancha que se puede haber llamar la mano de su señor don Quijote y con el tal andante que se le dijo:
>
> -¿Qué algún mucho se le parecía su corazón de tanto para que las encantados que se encantara la muy gra

## Muestra 5

Prompt: En un lugar de la Mancha · T=0.8 · top-p=0.9 · top-k=0 · semilla=42

> En un lugar de la Mancha que se puede haber llamar la molera. Algunas que vio lo que había de haber
> allá hermosa al don Quijote, dijo el cura, por aquel suelo, pero la persona no le había holar de morir su condecido, cuando

## Muestra 6

Prompt: En un lugar de la Mancha · T=1.0 · top-p=0.9 · top-k=0 · semilla=42

> En un lugar de la Mancha Sancho a todo lo que la sustentiese que se suplina la barbera de los dijo don Quijote de los roces del libro ni hermosa
> ley al duque comenzó de mi dispuesta y sabía a mi como vuesa merced algunas gra

## Muestra 7

Prompt: En un lugar de la Mancha · T=0.6 · top-p=0.9 · top-k=0 · semilla=123

> En un lugar de la Mancha que le puede hacer de la compañía de las muchas dos escuderos de don Quijote que había sido que se alegre en la merced de allí en el caballero, y a quien tenía en la rey que de caminar la mesma de la

## Muestra 8

Prompt: En un lugar de la Mancha · T=0.8 · top-p=0.9 · top-k=0 · semilla=123

> En un lugar de la Mancha que le puede hacer de la guardada se conoció en el verdadera que de tan grande la buena que verá venía los cuerpos y dignos del pueblo que lo que se los hay muy callar y muchos comenzados de aquel en

## Muestra 9

Prompt: En un lugar de la Mancha · T=1.0 · top-p=0.9 · top-k=0 · semilla=123

> En un lugar de la Mancha con la prestada ni dejar esta persona.
>
> -¿No trae en ser escuchado que es si vera -dijo Sancho-, pero que, cuya mejor monta del pueblo que lo que dormir -respondió don Quijote-; que, dijo:
>
> -De dos c

## Muestra 10

Prompt: Sancho Panza dijo · T=0.6 · top-p=0.9 · top-k=0 · semilla=7

> Sancho Panza dijo:
>
> -Pues más que está a la camina de la compañera con el escudero que en este levantaron las consejos y pensar de ver a la hija de su considerado de la deseo de las tales de su levantar la manera de s

## Muestra 11

Prompt: Sancho Panza dijo · T=0.8 · top-p=0.9 · top-k=0 · semilla=7

> Sancho Panza dijo:
>
> -Pues, que a quien se me puso hacer que se desacasa la presta que no le hace de allí hasta visto puesto en pobre escribir en la señora acercada de la menos que se le podrá el señor mesmo allí de mi

## Muestra 12

Prompt: Sancho Panza dijo · T=1.0 · top-p=0.9 · top-k=0 · semilla=7

> Sancho Panza dijo:
>
> -Pues, que adonde no la como hace cuando en que ser rengal, y, aunque la señora meredica
> levantados y ser lo que era para que desea los casas, que el moro del cielo, que no lo vuestra merced hallas

## Muestra 13

Prompt: Sancho Panza dijo · T=0.6 · top-p=0.9 · top-k=0 · semilla=42

> Sancho Panza dijo Sancho a los honras que se entre su amo se suplina la cabeza y se debe de ser en el verdad de la mujer de la razón de aquel amor y con la persona que se podía saber a mi compaña sin despertar las arr

## Muestra 14

Prompt: Sancho Panza dijo · T=0.8 · top-p=0.9 · top-k=0 · semilla=42

> Sancho Panza dijo Sancho a todo lo que la sustenta, si se le sucedió la mano en la misma gobierna de la señora Sancho para su cual que le le darados que venía de mi disparate y sabe de mi como vuestra merced puesta qu

## Muestra 15

Prompt: Sancho Panza dijo · T=1.0 · top-p=0.9 · top-k=0 · semilla=42

> Sancho Panza dijo Sancho a todo lo que la sustentiera que se suplina la barbera de los dijo don Quijote de los roces del libro ni hermosa
> ley al duque comenzó de mi dispuesta y sabía a mi como vuesa merced algunas gra

## Muestra 16

Prompt: Sancho Panza dijo · T=0.6 · top-p=0.9 · top-k=0 · semilla=123

> Sancho Panza dijo Sancho por la carga, que estaba que de su amo de la mano en mi poder a esta vida, y el suelo le suele traía de la cuenta de la cual que es lo que de los conferentes que el amor como se le dijo y tal

## Muestra 17

Prompt: Sancho Panza dijo · T=0.8 · top-p=0.9 · top-k=0 · semilla=123

> Sancho Panza dijo Sancho por la callada y en tan buena cosa, si no se había en aquel que es su verdad, despociente de la boca de no que me caballero por esto, que se me estoy el cual mano que me comenzó el mostrado en

## Muestra 18

Prompt: Sancho Panza dijo · T=1.0 · top-p=0.9 · top-k=0 · semilla=123

> Sancho Panza dijo con la prestada ni dejar en él, que dijo que tener verdaderamente de aquellos molios del dormir y hacer que por mejor mejor del pueblo que lo que dormir como tenga de amor de la mano, que se acompaña

## Muestra 19

Prompt: La noche · T=0.6 · top-p=0.9 · top-k=0 · semilla=7

> La noche de su haber de decir que lo me ha de todo esto se le ha estar de mis primeros que a los marados de mi señor la alguna que había de saber a mi caballero del cura, sin haber ser la mano el rico, y la s

## Muestra 20

Prompt: La noche · T=0.8 · top-p=0.9 · top-k=0 · semilla=7

> La noche de mi hablado de tierra que me ha caminado y desacasión en esto, que en la señora mejor que de su primero esta alguna que habéis hacer con estos que el moro de nuestro que no lo vuestra merced ha hec

## Muestra 21

Prompt: La noche · T=1.0 · top-p=0.9 · top-k=0 · semilla=7

> La noche tiene hablado de terrico que he hicieron en esto con la escudero que en la señora mejor que yo se
> desportaron a entender que se ha en los casas, que el moro del fin y por vuesa serdeza la acartaba ma

## Muestra 22

Prompt: La noche · T=0.6 · top-p=0.9 · top-k=0 · semilla=42

> La noche como por ella lo que la sustenta, si se le sucedió la mano en la misma grande esperanza al don Quijote de la razón de aquel amor y con la persona que se podía saber a mi compaña sin despertar las arr

## Muestra 23

Prompt: La noche · T=0.8 · top-p=0.9 · top-k=0 · semilla=42

> La noche como por ella lo que la sustenta, si se le sucedió la mano en la misma gobierna de la señora por la palabra del
> corazón la gallesa, de ver el tiempo de su lacante, de mi como vuestra merced
> puede arr

## Muestra 24

Prompt: La noche · T=1.0 · top-p=0.9 · top-k=0 · semilla=42

> La noche como por esto
> porque la sus cabeza, que se sucedió la barbera de los dijo don Quijote del susportido
> no se puede hacer de aquéllos que venía de mi disparate y sabía a mi como vuesa merced algunas gra

## Muestra 25

Prompt: La noche · T=0.6 · top-p=0.9 · top-k=0 · semilla=123

> La noche se había de tener y caminar a personas, que yo se entre el corredero a esta vida, y el suelo le suele traía de la cuenta de la cual que es lo que de los conferentes que el amor como se le dijo y tal

## Muestra 26

Prompt: La noche · T=0.8 · top-p=0.9 · top-k=0 · semilla=123

> La noche se había de tener y caminar a personas, que yo venía ser el mundo de aquellos dos andantes, que yo a esto, cuya mejor menos del pueblo que lo que de los gobernadores a mi había comenzado en su parte

## Muestra 27

Prompt: La noche · T=1.0 · top-p=0.9 · top-k=0 · semilla=123

> La noche se has poder más de
> camino y barbero como las rey tan esperadas, dijo el mayor la buena que viene hacer que
> por mejor mejor del pueblo que lo que dormir como tenga de amor de la mano, que se acompaña
