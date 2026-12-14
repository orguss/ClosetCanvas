export function AboutPage() {
  return (
    <section className="page">
      <h1>About</h1>
      <p>
        Closet Canvas learns your taste from rankings. Each round shows five apparel items. You order them from most to
        least preferred. A Bradley-Terry model turns those pairwise preferences into a taste vector. LinUCB chooses the
        next slate, balancing items the model likes against items it is unsure about.
      </p>
      <p>
        Simulator results come from synthetic users with known taste. They check that the learning loop works. They
        are not human validation. A human pilot is required before any claim about real shoppers.
      </p>
      <p>
        Design notes and decisions are in <code>docs/rl_recommender_design.md</code> and <code>docs/adr/</code>.
      </p>
    </section>
  );
}
