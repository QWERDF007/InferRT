// Sphinx's Chinese index omits isolated Han characters. Match the vocabulary used at build time.
window.splitQuery = function (query) {
  const tokens = query.match(/[\p{L}\p{N}_]+/gu) || [];
  const index = typeof Search !== 'undefined' && Search._index;
  if (!index) return tokens;
  const known = word => Object.hasOwn(index.terms, word.toLowerCase()) || Object.hasOwn(index.titleterms, word.toLowerCase());
  return tokens.flatMap(token => {
    if (!/\p{Script=Han}/u.test(token) || known(token)) return [token];
    const words = [];
    let unmapped = 0;
    for (let i = 0; i < token.length;) {
      const rest = token.slice(i);
      let word = rest.match(/^[a-z0-9_]+/i)?.[0];
      if (word && !known(word)) return [token];
      if (!word) {
        let n = rest.length;
        while (n && !known(rest.slice(0, n))) --n;
        if (!n) {
          if (++unmapped > 1) return [token];
          i += String.fromCodePoint(rest.codePointAt(0)).length;
          continue;
        }
        word = rest.slice(0, n);
      }
      words.push(word);
      unmapped = 0;
      i += word.length;
    }
    return words.length ? words : [token];
  });
};
