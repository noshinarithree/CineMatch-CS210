-- Run against movies.db
SELECT m.title, COUNT(*) AS n, AVG(r.rating) AS mean_rating FROM movies m JOIN ratings r USING(movieId) GROUP BY m.movieId ORDER BY n DESC LIMIT 20;
WITH stats AS (SELECT movieId, COUNT(*) AS n, AVG(rating) AS mean_rating FROM ratings GROUP BY movieId) SELECT m.title, s.n, s.mean_rating, DENSE_RANK() OVER (ORDER BY s.mean_rating DESC) AS rating_rank FROM stats s JOIN movies m USING(movieId) WHERE s.n >= 10 ORDER BY rating_rank LIMIT 30;
SELECT rating, COUNT(*) AS n FROM ratings GROUP BY rating ORDER BY rating;
PRAGMA foreign_key_check;
