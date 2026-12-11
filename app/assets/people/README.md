# Leader photos (optional)

The Home carousel, the leader grid and the Person page show `app/assets/people/<person_id>.jpg`
(or `.png`, `.webp`) when the file exists; the id is the `person_id` of `config/universe.yaml`.
Without a file they show the person's initials, so the app works with no photo at all.

Rules for adding a photo:
- only photos with a free licence (Wikimedia Commons, CC BY or CC BY-SA, or public domain),
  never a press agency or paparazzi photo;
- keep the licence and author in `CREDITS.md` in this folder (one line per photo);
- portrait crop, about 600 x 800 px, face roughly centred (the carousel shows a 3:4 frame).
