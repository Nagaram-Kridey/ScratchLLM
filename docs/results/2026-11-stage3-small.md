# Stage 3 results: `small` on free Kaggle GPUs

Model: `small`, 109,529,856 parameters (12 layers, width 768, 12 heads, context 1024, vocabulary 32,000), trained from scratch on one Kaggle T4 in float16, cost ₹0. The owner chose this free option at the Stage 2 gate instead of renting a GPU for `target`.

## Verdict by part of Stage 3 (spec section 6)

| Part | Result |
|---|---|
| Pretrain at the approved size | **Done.** All 19,000 planned steps of 131,072 tokens (2.49 billion tokens of FineWeb-Edu) over six 10.5-hour Kaggle sessions. Final held-out loss 3.101 (train 3.075). |
| Chat-tune | **Done.** 100 steps from the pretrained weights, loss on assistant replies only. |
| Run the evals | **Done.** Pretrained model: held-out loss 3.113 against a word-frequency baseline of 7.611 (perplexity 22.49). Chat model: chat score **32%**, and 98% of replies stopped with `<|end|>`. |
| Publish code, weights, licence table, write-up | **Done.** The code, licence table, this write-up and the eval files are in the repo. The weights are the GitHub Release [`small-110m-v1`](https://github.com/Nagaram-Kridey/ScratchLLM/releases/tag/small-110m-v1): float16 base and chat models (219.1 MB each) and the tokenizer, under Apache-2.0, with SHA-256 hashes in the release notes. |

Chat score against Stage 1: **32% (16 of 50) against 6% (3 of 50)** for `tiny`. The replies are now real English sentences on the topic of the question, and simple facts are often right ("Fish live in oceans, lakes, and rivers."). Counting and colours of named things are still wrong ("One plus one is a number that is equal to zero.").

## Reading the results

- **Pretrained model.** The samples are grammatical web-style English, not children's stories: the training text is educational web pages, not TinyStories. A sample keeps the prompt's topic for a sentence or two, then drifts into news, history or advice text. Several fall into repetition loops (sample 3, "He got a big ball.", and sample 14). The fixed prompts are the Stage 1 story openings, which suit TinyStories better than this data.
- **Chat model.** Every question gets an answer-shaped reply in one or two sentences, and only one of 50 ran to the length limit ("How many fingers are on one hand?" looped on "0.0001."). Right answers cluster in opposites (5 of 10), "What is a …?" definitions (5 of 8) and colours (2 of 5: grass and snow). All seven number questions (sums and "How many …?") are wrong, and so are two of the three animal sounds.
- **The score is generous in places.** A reply counts as correct when it contains an accepted word anywhere. For example, "What is the opposite of hot?" scores because the reply mentions "cold temperatures", not because it says "cold". The 32% is a ceiling on real correctness, not an exact count.

## Runs

- **Pretraining.** 19,000 steps × 131,072 tokens (128 sequences of 1,024 per step) = 2.49 billion tokens, about 23 tokens per parameter. About 13,200–14,150 tokens/s, so about 53 GPU-hours over six Kaggle sessions (notebook versions 3 to 8), each resuming from the previous session's checkpoint.
- **Data.** FineWeb-Edu `sample-10BT`, files 000–003 (ODC-By 1.0, also subject to Common Crawl's terms of use). The owner approved it at the Stage 2 gate.
- **Chat tuning.** `configs/small-chat.toml`: 100 steps × 16,384 tokens, learning rate 1e-4, 10 warm-up steps, on Everyday Conversations (Apache-2.0, revision `14f543216b9ba42b6b951dc5bd199460d193b162`, 2,379 dialogues). The files were checked against the registry hashes on Kaggle before use. The 50 chat-set questions were excluded, but none of them appeared in the data, so nothing was removed. Prepared tokens: 406,621 for training and 4,395 held out, so 100 steps is about four passes. It ran in notebook version 9, about 13,500 tokens/s, in the same session as both evals (3,191 s in total).

### Pretraining loss curve

| Step | Train loss | Held-out loss |
|---|---|---|
| 250 | 7.283 | 5.923 |
| 500 | | 4.97 |
| 8500 | 3.267 | 3.293 |
| 9000 | 3.257 | 3.279 |
| 10000 | 3.228 | 3.251 |
| 10500 | 3.214 | 3.240 |
| 11000 | 3.203 | 3.229 |
| 14000 | 3.130 | 3.158 |
| 15000 | 3.115 | 3.142 |
| 16000 | 3.101 | 3.126 |
| 17000 | 3.089 | 3.115 |
| 17500 | 3.085 | 3.110 |
| 18250 | 3.081 | 3.104 |
| 18500 | 3.082 | 3.103 |
| 18750 | 3.074 | 3.101 |
| 19000 | 3.075 | 3.101 |

These rows were read from the Kaggle session logs while the run was being watched, so some steps are missing (for example 1,000–8,000). The complete log is `run/log.jsonl` in the notebook's output, which Kaggle's file viewer shows only one line of. Held-out loss fell at every reading, and train and held-out stayed within 0.03 of each other from step 8,500 on, so the model was not overfitting.

The eval's own held-out figure for the final checkpoint is 3.113, against 3.101 in the training log. The eval draws its own held-out batches, so the two figures differ slightly.

### Chat tuning loss curve

| Step | Train loss | Held-out loss |
|---|---|---|
| 10 | 2.281 | 1.837 |
| 20 | 1.719 | 1.661 |
| 30 | 1.525 | 1.613 |
| 40 | 1.368 | 1.600 |
| 50 | 1.285 | 1.590 |
| 60 | 1.164 | 1.584 |
| 70 | 1.138 | **1.579** |
| 80 | 1.035 | 1.591 |
| 90 | 1.006 | 1.591 |
| 100 | 1.031 | 1.586 |

Held-out loss was lowest at step 70 and flat after it, while train loss kept falling. That is the start of overfitting on 0.4 million tokens. The saved checkpoint is step 100, within 0.007 of the best. These losses are on assistant tokens only, so they are not comparable with the pretraining figures. The chat eval's 2.610 is on all held-out chat tokens.

## Notes for next time

- **The pretrained-model eval took 48 minutes, but only 1 minute 18 seconds of that was CPU time.** The word-frequency baseline counts every token of the 5 GB `train.bin`, which it read straight from `/kaggle/input`, and reading there is slow. Copying the data to `/tmp` first, as training does, should cut this to a few minutes.
- **Chat tuning could stop at about 70 steps** with no loss in held-out quality.

## Ten chat exchanges

- **you>** What sound does a dog make?  
  **model>** A dog makes a sound by using its teeth to make a noise called a bark. It can be loud or soft, depending on the breed and size of the dog.  
  stopped with `<|end|>`: yes; accepted answer: yes
- **you>** What sound does a cat make?  
  **model>** A cat makes a sound by using vibrations in the air, like a heartbeat or a whistle.  
  stopped with `<|end|>`: yes; accepted answer: no
- **you>** What sound does a cow make?  
  **model>** A cow makes a sound when it beats its mother. When it beats its mother, it's a cow.  
  stopped with `<|end|>`: yes; accepted answer: no
- **you>** What animal gives us milk?  
  **model>** The milk of animals is called milk. It's the stuff our bodies need to grow and develop.  
  stopped with `<|end|>`: yes; accepted answer: no
- **you>** What animal says quack?  
  **model>** Quack is a type of animal that is often used in traditional medicine to treat a variety of health conditions, such as arthritis, diabetes, and heart disease.  
  stopped with `<|end|>`: yes; accepted answer: no
- **you>** Where do fish live?  
  **model>** Fish live in oceans, lakes, and rivers. They can also live in forests and on land.  
  stopped with `<|end|>`: yes; accepted answer: yes
- **you>** What do bees make?  
  **model>** Calls for food are made by bees. They are attracted to food, and they use their sense of smell to find it.  
  stopped with `<|end|>`: yes; accepted answer: no
- **you>** How many legs does a dog have?  
  **model>** The number of legs a dog has varies depending on the breed and size of the dog. Generally, dogs with a high-powered breed tend to have more legs than those with a low-powered breed, but they can also have different numbers of legs depending on their breed and size.  
  stopped with `<|end|>`: yes; accepted answer: no
- **you>** What animal has a very long neck?  
  **model>** A dog, cat, or something else has a very long neck.  
  stopped with `<|end|>`: yes; accepted answer: no
- **you>** What do birds use to fly?  
  **model>** Birds use to fly to find food, drink, and rest. They also use their wings to fly.  
  stopped with `<|end|>`: yes; accepted answer: yes

All 50 are in `2026-11-stage3-chat.json`.

## The 20 fixed-prompt samples (pretrained model)

### 1

> Once upon a time, there was a little dog named “Pete” who was the perfect companion for the many monkeys in the neighborhood. The story goes that he showed them how to use the dog to chase the monkey in order to escape. Once the monkey was outside, he explained how to use the dog to chase the monkey.
>
> Pete used his dogs to chase the monkey and so on. He would chase the monkey and then he would chase the monkey and so on. When he was done with his dogs, he would then go into the jungle. The fact that he was not used to the animals means that he needed to use the dogs

### 2

> One day, a girl named Lily went to the park and read out the story about a particular girl that day.
>
> “It’s the story of a very special girl who got into trouble with a law enforcement officer,” said Lily. “What happened to her and I think she got into trouble because she was 13 and she was 14. She was a very special girl. She was a very special girl. She had to get to the park because of the law.”
>
> “The women in the park used to go out and talk to each other for one day,” said Lily. “But that’s not what happened to Lily.”

### 3

> Tom had a big red ball. He was a very big big ball. He got a big ball and another big ball. He got a big big ball. He got a big big ball. He got a big big ball. He got a big ball. He got a big ball. He got a big ball. He got a big ball.
>
> He got a big ball and a big ball. He got a big ball. He got a big ball and a big ball. He got a big ball and a big ball. He got a big ball. He got a big ball and a big ball. He got a big ball

### 4

> The little cat was sad because I was a good cat.
>
> About a year ago, I was my friend. My father had died in a plane crash. But I have never been to this country of ours. I was only a little child, and I would have never had a real encounter with that pet. I was a little kid, and there were so many animals living around. I would not be able to get out of bed and go to school, because then I would be in the same room where I was. I would not have even heard of my father. I had been involved in the war and had been

### 5

> It was a sunny day, so the children enjoyed playing with the light, while the children were playing.
>
> The children enjoyed a bath, snacking on snacks. The children were surprised to find themselves in a group of two. They decided to perform a song that was not part of the story. They were very excited and had a great time singing the song.
>
> This will be a very busy day so please look around the classroom and check on the children for a snack.
>
> Please don’t forget to look around!

### 6

> Once there was a bird who could not hear, or a bird who could not hear, and the bird was frightened, and then the bird came out, and he went to go and do that, and he said, ‘Hold on, it’s over!’, and there was a bird who was afraid, and he said, ‘We’ve got to take it…the bird in the last sentence is over.’ So he went to do that, and he said, ‘I can’t help it, this bird is over!’ So he said to the bird, ‘It’s over!’ and it was

### 7

> Mia and her mom went to the shop to buy a home. She was willing to take the time to educate herself and to understand her struggles. She understood that she was not alone.
>
> At first, Zamzam called her sister “B.J.” but when her mother said that she couldn’t give up her mind, she turned to Zamzam. Zamzam knew she could give her mother a sense of determination and determination when faced with the challenges of life. She knew she was not alone, but she understood that she was not alone.
>
> Zamzam was an advocate for women and a writer.

### 8

> The old man had a small boat. Every morning he would swim ashore with a friend who was about to be dropped in the water. He could not walk, and was very poor. The water was very dirty, and nobody could help him. He was in a hurry to get home. There was a man on the boat, a man with a small child, who had a very poor job. He had to work very hard to get his clothes to fit in, and to help him. He was able to get them by his own hard labour. He was very tired, and had a very large abdomen. Every morning he went to the water,

### 9

> Ben found a shiny box under his bed. Inside the box he was breathing, and was following the pattern he had been playing for years. He said, “I don’t want to follow the group of children but I want to help them with the learning.”
>
> In the spring of 1952, President Harry S. Truman recommended that children go to school on a day-to-day basis. He wanted his country to use this opportunity to help the nation’s children achieve his dream of equal educational opportunity and a bright future in the world.
>
> The National Education Association (NEA) asked the president to make the education policy statement. The president said

### 10

> A little rabbit lived in a hole near the big tree. One night a lion appeared at the door of a large house, and when they came out they would say, “I don’t want to live here. I want to see my food.” And they would go away for a while and then they would stop and let their meal disappear.
>
> The animal that we call the lizard has a snake in its mouth. The frog has a tooth in its jaw, which it uses to bite its prey. The lizard is usually half the size of a rabbit, and has a larger head than a rabbit, which is found in both South America and Asia.

### 11

> "Can I play with you?" asked the small bear.
>
> It was up to the animal's owner, Jacques, to know if there was a connection or if the animal would have the same problem. "It's a little strange," said an unlucky bear, "but it's probably not a problem for me, because I can't play with it at all. It's a basic habit. I don't know if the bear has it, but I can play with it. I can play with it when I need it, and I can play with it when I need it."
>
> The bear's response

### 12

> The rain fell all day, and Samsung had a stroke of his motor, and it was too late to give him the rest of his life.
>
> We have been doing our best to protect you and our customers, and we have been working hard to keep you and your company safe. If you need help, we have helped you.
>
> Please contact our office today to begin your journey of protection.
>
> Lots of Luck Down
>
> Just like the water, the weather is unpredictable. I personally have been lucky enough to have a good storm, and I’m lucky enough to be able to enjoy our day with others who

### 13

> Anna loved to draw. One day she drew a picture that we had recently returned from our last visit to Manteo.
>
> Although she loves to draw, her interest in art and literature has always been – despite the fact that there are no formal school art schools, we do have art schools all over the country and a good number of art schools even in the US. I was inspired by the beauty of her mother’s drawing and the way it brought to me.
>
> “I loved that I had done some drawing, but I wanted to go to a little art school. After all, I’m not an artist. I love

### 14

> There was a frog who wanted to jump over a mountain range and it was a big boy who got kicked and ran away. He was just a wee frog who wanted to jump over a mountain range.
>
> Jonathan McFaul's penchant for blackberries and beech trees had been his favorite. He was a big man who loved his dogs, and he was also a big man who loved his dogs. He wanted to make his life better.
>
> He was very big. He was a big man and he was a big man. He was a big man and he was a big man. He was a big man and

### 15

> The baby duck lost his mother. He looked like a baby duck and was scared. He died of malaria.
>
> “You know, what happened to the baby duck?” he asked. “You’ve killed it. And you’re a duck and I’m a duck, just because I am afraid of a duck and I’m scared of a duck.”
>
> As the baby duck was lost, he turned to his mother and told him that he had been suckled. He walked onto the bathtub and told him that he was suckling.
>
> Then the baby duck returned. It started to lose its head. But after

### 16

> Once upon a time, a kind queen lived in a tower under a tree. She ate the grain, roasted it and made it into bread for herself, her home, her house, her house, her house and her home. Now, a young girl with a little sister who was having a night of fun at a great, lovely and lovely house, had a mother who was sure that she would be happy with her daughter’s house, her own, her house, her house and the rest of her home. All that she had been to was one, he thought.
>
> Nice, beautiful girl. Beautiful, beautiful boy.
>
> N

### 17

> Jack was scared of the dark, but the humor and wit of his friends and family was excellent. He wrote and performed for newspapers as well as for the Underground Railroad.
>
> The next newspaper to win the Pulitzer Prize in 1885 was The Vigilant. It was the only newspaper that was run by the South Riding of the North (1885-1886). It was called The South Riding and was founded in Pennsylvania by Major General Daniel R. Ruff. It was considered to be one of the finest newspapers in the country and served as the national front page for the Underground Railroad.
>
> The final newspaper to win

### 18

> The two friends found a big hill and decided to go to the best park on the hill. They decided to go to their favorite park in the house of the Grandfather's and they left for the best park in the house of the Grandfather. The Grandfather's was the best park in the house of the Grandfather.
>
> The Grandfather had been the most well-known historian and he had collected the wealth of the city. He also had the greatest information concerning the area. He had been the first to compare the two towns. He had the only copy of the Old Testament at the Holy Bible, and he had been the

### 19

> Every day after school, the boy fed up with his mother and sister, and the father did not even eat a meal, and the father is not likely to remember the events in that life.
>
> The sudden, unavoidable death of a child is not the only way that a father thinks of this child. A father believes the child will die as well. He thinks the child will never have a chance to live. The father also fears the child will die.
>
> If a father had to become a whole family, then he could not become one. A father has no choice but to be in the family.
>
> The father has to

### 20

> The little girl opened the door and saw her mother, who was a much needed accommodation, and she was sleeping. She was very nauseous. She was crying. She thought she was crying from the way she was sleeping. She was miserable. She had to go to the hospital for the rest of the night. She could not sleep, but the other women in the hospital noticed her. There was a small and slight stench in her throat. It was difficult to breathe. She was very sleepy.
>
> As the night drew near she cried a lot. She was very poor and had not much food. She had no clothes
