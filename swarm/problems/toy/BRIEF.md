# A small law, found together

A rehearsal: a team of three finds a hidden law piece by piece. There is a function of one number x between -3 and 3. The brain says what it thinks the value is; it begins with nothing and always says 0. It is made of parts that add up.

IN PLAY: none, this is a rehearsal of the way the team works.
GOAL: say the value of the hidden function for every x between -3 and 3 as exactly as possible.

## What there is

The law is a sum of a few simple pieces of different kinds (something that waves, something that bends, something that jumps). ./losses shows points that were asked, with the true value and what the brain said. A part is a file with `class Part(Base)` and one method `term(self, x)` that gives a number; what the parts say is added up. A life is one question; its mark is 1 when the answer is exact and falls to 0 when it is off by 2.
