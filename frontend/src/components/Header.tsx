export default function Header() {
  return (
    <header className="text-center py-8 md:py-12 mb-6">
      <h1 className="text-4xl md:text-5xl font-bold text-white">
        🎨 AI Background Remover
      </h1>
      <p className="mt-4 text-lg text-slate-400">
        Remove backgrounds from any image using AI
      </p>
      <p className="mt-3 text-sm text-slate-500">
        Handles bokeh &bull; blur &bull; hair &bull; fur &bull; glass &bull; low
        contrast
      </p>
    </header>
  );
}
