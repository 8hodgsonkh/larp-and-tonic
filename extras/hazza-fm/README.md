# Hazza FM

An extra radio station that plays your YouTube Music, with the song's name in the radio list. Linux only for now: the
game side works anywhere, the helper that feeds it does not.

1. `./ytm-radio /path/to/Larp/bin/radio.ring` (needs `pactl`, `parec`, `playerctl`)
2. start the game with `LARP_RADIO=1`
3. tune to Hazza FM in the radio list

`LARP_RADIO_NAME` renames it; `LARP_RADIO_GAIN_DB` (4) and `LARP_RADIO_BASS_DB` (5) set its sound. It borrows the music and
logo slot of one locked station, so that station's tile shows the Hazza FM logo too.
