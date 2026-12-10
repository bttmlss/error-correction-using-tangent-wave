# Alpha to omega — skip the intermediary

Adrian, 2026-12-09. His words:

tan = sin/cos

Going from alpha to omega, and skipping the intermediary. You use the tangent wave to bend the path of the next token prediction.

Take each word and hash it, then make the hash into a set of numbers, then add the numbers up and divide by how many there are, and that number becomes a single float.

You go input, run, output, error sign.

The output goes into the token stream.

Error sign is the remainder of how far off the Y was from the target.

If the remainder is over 1 or under -1, it just defaults to 1 or -1.

0 stays an infinity — unreachable.

When they win, inject a zero in the token stream.

Make it to where the model can reach zero error.

The remainder is calculated based on the difference to the target.

Add backprop — train the model on the questions.

Take the residual of the target on the first run and make the new target the array of residuals from that point forward. We aren't after the target anymore, we're after the error signal.

Try meridian backprop next.

Meridian backprop: correct the backprop itself — calculate the error of the last backprop pass. Backprop hands you a residual for each weight, the difference between the nudge it gave and the nudge that would have been perfect. Stack each weight's error into a list and treat that list as a new target.

Meridian backprop tried Dec 9: 31/32, same as plain backprop. The one miss is still the days question — the model says "7 days" and the scorer wants the word "seven".

Chained rounds Dec 9 (plain + meridian back to back, each picking up from the last adapter): gains on round 1 — one plain round on top of the meridian adapter got 32/32, the days question finally flipped to "seven". Best adapter: alpha_omega_chain_r1_plain.

Bias set to 1 Dec 10 (lora_bias=True, the LoRA B bias term on): plain round 32/32 set 1, 30/32 set 2 — no help, one worse on soup ("I use chopsticks").

Run the model using random words until its bank fills up.

The target is random questions, like preschool quiz questions. Is the grass green? Is the sky blue?
