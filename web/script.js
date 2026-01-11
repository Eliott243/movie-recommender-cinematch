const API_URL = "http://localhost:8000";

// Helper to create movie card
function createMovieCard(movie) {
    const card = document.createElement('div');
    card.className = 'movie-card';

    card.innerHTML = `
        <img src="${movie.image}" alt="${movie.title}">
        <div class="card-info">
            <h4>${movie.title}</h4>
            <div class="score">${movie.score}${typeof movie.score === 'number' ? '/5 Match' : ''}</div>
            <small>${movie.genres ? movie.genres.split('|')[0] : 'Genre'}</small>
        </div>
    `;
    return card;
}

async function getRecommendations() {
    const userIdInput = document.getElementById('userId');
    const container = document.getElementById('recommendations-container');
    const userId = userIdInput.value;

    container.innerHTML = '<div class="loading-spinner">Loading recommendations...</div>';

    try {
        const response = await fetch(`${API_URL}/recommend/${userId}`);
        const data = await response.json();

        container.innerHTML = '';

        if (data.recommendations && data.recommendations.length > 0) {
            data.recommendations.forEach(movie => {
                const card = createMovieCard(movie);
                container.appendChild(card);
            });
        } else {
            container.innerHTML = '<p>No recommendations found.</p>';
        }

    } catch (error) {
        console.error("Error fetching recommendations:", error);
        container.innerHTML = '<p style="color:red">Error connecting to server. Make sure api.py is running.</p>';
    }
}

async function getTrending() {
    const container = document.getElementById('trending-container');

    try {
        const response = await fetch(`${API_URL}/trending`);
        const data = await response.json();

        container.innerHTML = '';

        if (data.trending && data.trending.length > 0) {
            data.trending.forEach(movie => {
                const card = createMovieCard(movie);
                container.appendChild(card);
            });
        } else {
            container.innerHTML = '<p>No trending movies found.</p>';
        }

    } catch (error) {
        console.error("Error fetching trending:", error);
        container.innerHTML = '<p style="color:red">Error loading trending.</p>';
    }
}

// Initial load
document.addEventListener('DOMContentLoaded', () => {
    // Expose function globally so button can call it
    window.getRecommendations = getRecommendations;
    getRecommendations();
    getTrending();
});
