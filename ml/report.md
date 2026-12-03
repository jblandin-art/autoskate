<!--
REPORT TEMPLATE - Replace every bracketed instruction and all lorem ipsum.
The two pages below include the title, two small figures, and works cited.
Keep the title block compact, and check the exported PDF: renderers and
replacement text can change pagination. The assignment asks for a cover page;
this template uses a title block instead of a separate page to fit two pages.
Confirm with the instructor if a separate cover page is mandatory.
-->
<style>
@page { size: letter; margin: 0.6in; }
body { font-family: Arial, sans-serif; font-size: 10pt; line-height: 1.15; }
h1 { font-size: 15pt; margin: 0 0 4pt; }
h2 { font-size: 11pt; margin: 7pt 0 3pt; }
p { margin: 3pt 0 5pt; }
.figure-placeholder { border: 1px solid #888; height: 0.9in; text-align: center; padding: 4pt; box-sizing: border-box; }
.caption { font-size: 9pt; margin: 2pt 0 5pt; }
.page-break { break-before: page; page-break-before: always; }
p { overflow-wrap: anywhere; }
</style>

# Learning a Skateboarding Trick Sequence

**Josiah Blanding** | Intro to Machine Learning / Li Yang | 12/2/2026

## Introduction

The goal is to learn from a competitive Skate 3 players trick sequences, allowing the sequences to be pulled off autonomously. There are many moving parts to completing these trick sequences. Manuevering the left stick with the right timing and magnitude to get the desired spin, initiating a dark catch (a certain variant of a trick that's spammed in competitive play), and finishing that dark catch. This is what we set out to learn. 

![Photo of different features](skate3screenshot.png)

## Data and Exploration

In terms of data, all data is self recorded. As I play for a 30 minutes or so, we take a sample at every game tick which is about 60 samples a second. This samples contain the following features, `velocity_x`, `velocity_y`, `velocity_z`, `heading_yaw`, `airborne`, `time_in_air`, `spin_angle`, `spin_velocity` `state_category`, `body_flipping`, `l2`, `dpad_up`, `l1`, `right_stick_x`, `right_stick_y`. The velocity is important because you should only be doing tricks with speed (doing tricks with no speed gets extremely low points), you need the orientation of the skater (heading_yaw) because it gives you information on the skater's current stance. Airborne for separating airborn activity from grounded activity. Time in air will be removed as it is likely unrelevant. Spin angle may also be removed as it could be redundant with heading_yaw. Spin velocity to help figure out what the magnitude of our left stick prediction should be. State category for likely relavant infomration like whether or not the skater is off their board. Body flipping will be removed as it's irrelevant for the playstyle that we're imitating. L2 for predicting when to grab the board, dpad up and L1 for predicting when we want to go back to a session marker. The right stick for predicting last minute board manipulation when landing. 

![Photo of different features](feature-circles.png)

![Photo of different features](feature-timeline.png)

You can see that L1 and dpad up are always used together at a regular interval. This is expected as this is the game shortcut to go back to a previous location, which I would use at the end of a trick sequence. You can notice a series of tricking through the airborne statistic which regularly shows a change in that state. You can also see L2 being initiated on a regular basis which is always followed by a short or long period of not being airborne. Which makes sense because the grab is how we land. Based on this graph alone, I can see how it would be difficult to learn the everything about the trick sequence from these features. Specifically velocity x, y and z may be far more helpful if they're relative to the skater's facing direction rather than world relative, but as of now they are world relative. You can see with body flipping that it's at a constant zero which is expected because we are not doing any flipping with this play style. The feature should be removed in future iterations. 

## Preprocessing and Methods

We use two neural network perceptron algorithms with multiple layers in order to tackle this problem. One is a regressor while the other is a classifier. The inputs for the controller have a lot of continous values that we want to capture while coosing what trick we want to do is discrete, hence two algorithms. We've already spoken on why some of the current inputs are present. We use a standard 80/20 test split for the continous-control model (the model that predicts continous inputs like the left and right stick values), whilst the trick classifier model does not have a separate test split. 

We could have simulated all controller freely but I opted to not do that. I gave it a shot but it proved tricky so I instead relied on a more limited approach. Instead of learning the speed at which to start tricking, we implemented a hard gate that doesn't allow the ai to start tricking until it reaches a certain speed. The other big hardcoded constraint is that we forced the AI to do a certain trick following a darkcatch because it's essential to the trick sequence to work. If the project is worked on more in the future, working towards learning that instead would be ideal. 



<div class="page-break"></div>

## Results and Discussion

The statistical results of the continous model are as follows; Overall MAE (Mean absolute error) - 0.0538, left stick X / Y - 0.1424 / 0.1353, Right stick X / Y - 0.0248 / 0.0222, Push / X button - 0.0486, L2 - 0.0199, D-pad Up - 0.0188, L1 - 0.0181. 

The visual results of the algorithm leave a good bit to be desired. As of now, the model is able to initiate the trick sequence. This means it's able to do a trick, then spin the right amount to do a 180. Afterwards, it takes too long to initiate another trick whilst in the right stance (it only has about 2 seconds to do so), so the stance changes which doesn't allow the model to ge tto the best part of the trick sequence. Normally, a player would then start to do 360s after the initial 180. But since the model takes too long to do it's second trick, it gets stuck doing 180s instead. It also has a lot of unhinged or unexplainable behavior. Like sometimes not doing the full 360 and only turning about 30 degrees instead. A feature I think would be helpful to add is trick count. Since 180s should only really be done as the first trick in a sequence. 

This project is very limited in its scope but it still encompasses a lot of variables that are hard to account for. Getting this model to faithfully represent the entirety of the competitive player's decisions and experience would be a large undertaking compared to this project, but this project is able to at least imitate a small part of it. 

![Photo of different features](model-statistics.png)

## Conclusion

This problem of predicting competitive Skate 3 player behavior is one that is complex and requires a mindful approach to feature selection and data processing. In order to have a strong influence on how the model learns, one may want to consider making each data sample more meaningful. As of now, the problem remains unsolved and in need of further attention. 

## Acknowledgment and Source Code

AI agents generated the bridge between ML and the game. The code that is used to extract data from playsessions and to input the predictions from the model into the actual game was made with the help of Copilot. 

Source Code: https://github.com/jblandin-art/autoskate

## Works Cited

Géron, Aurélien. “The Machine Learning Landscape.” Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 2nd ed., O’Reilly Media, 2019, www.oreilly.com/library/view/hands-on-machine-learning/9781492032632/ch01.html.