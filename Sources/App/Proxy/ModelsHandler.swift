#if canImport(FoundationEssentials)
import FoundationEssentials
#else
import Foundation
#endif

import AsyncHTTPClient
import Hummingbird
import Logging
import NIOCore
import NIOHTTP1

/// Cross-region prefixes used by SYSTEM_DEFINED inference profiles.
/// Matches the JS proxy's `/^(us|eu|ap)\./` regex.
private let crossRegionPrefixes = ["us.", "eu.", "ap."]

// MARK: - Model Cache

actor ModelCache {
    private var cachedModels: [Model]?
    private var idMapping: [String: String]?
    private var lastFetch: Date?
    private let ttl: TimeInterval

    init(ttl: TimeInterval) {
        self.ttl = ttl
    }

    func get() -> (models: [Model], mapping: [String: String])? {
        guard let models = cachedModels,
              let mapping = idMapping,
              let lastFetch,
              Date().timeIntervalSince(lastFetch) < ttl
        else {
            return nil
        }
        return (models, mapping)
    }

    func set(_ models: [Model], mapping: [String: String]) {
        cachedModels = models
        idMapping = mapping
        lastFetch = Date()
    }
}

// MARK: - Models Handler

struct ModelsHandler<Signer: RequestSigning, Client: HTTPRequestSending>: Sendable {
    let signingClient: Signer
    let httpClient: Client
    let cache: ModelCache
    let requestTimeout: TimeAmount
    let logger: Logger

    func fetchModels() async throws -> [Model] {
        if let cached = await cache.get() {
            logger.trace("Returning \(cached.models.count) cached models")
            return cached.models
        }

        // Primary: SYSTEM_DEFINED cross-region inference profiles (matches JS proxy)
        let profiles = await fetchSystemDefinedInferenceProfiles()

        var models: [Model] = []
        var mapping: [String: String] = [:]
        var seen = Set<String>()

        for profile in profiles {
            let profileId = profile.inferenceProfileId

            // Filter to cross-region prefixes (us./eu./ap.) — mirrors the JS regex
            guard crossRegionPrefixes.contains(where: { profileId.hasPrefix($0) }) else { continue }
            guard !seen.contains(profileId) else { continue }
            seen.insert(profileId)

            let ownedBy = profileId.components(separatedBy: ".").dropFirst().first ?? "anthropic"
            let model = Model(
                id: profileId,
                object: "model",
                created: 1_700_000_000,
                ownedBy: ownedBy,
                name: profile.inferenceProfileName,
                status: profile.status
            )
            models.append(model)
            mapping[profileId] = profileId
        }

        logger.debug("Fetched \(models.count) SYSTEM_DEFINED cross-region inference profile models")

        if models.isEmpty {
            logger.warning("No SYSTEM_DEFINED inference profiles found, falling back to ListFoundationModels")
            return try await fetchFoundationModels()
        }

        await cache.set(models, mapping: mapping)
        return models
    }

    func resolveModelID(_ clientModel: String) async throws -> String {
        var input = clientModel
        if input.hasPrefix("anthropic/") {
            input = String(input.dropFirst("anthropic/".count))
        }

        if await cache.get() == nil {
            _ = try? await fetchModels()
        }

        if input.contains("anthropic.") || crossRegionPrefixes.contains(where: { input.hasPrefix($0) }) {
            return input
        }

        guard let cached = await cache.get() else {
            throw ModelError.modelNotFound(clientModel)
        }

        if let id = cached.mapping[input] {
            return id
        }

        if let match = cached.models.first(where: { $0.id.contains(input) }) {
            return cached.mapping[match.id] ?? match.id
        }

        let normalized = input.replacingOccurrences(of: ".", with: "-")
        if let match = cached.models.first(where: { $0.id.contains(normalized) }) {
            return cached.mapping[match.id] ?? match.id
        }

        throw ModelError.modelNotFound(clientModel)
    }

    // MARK: - Route Handlers

    func listModels(request: Request, context: some RequestContext) async throws -> Response {
        let models = try await fetchModels()
        let modelList = ModelList(object: "list", data: models)
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        let data = try encoder.encode(modelList)
        return Response(
            status: .ok,
            headers: [.contentType: "application/json"],
            body: .init(byteBuffer: ByteBuffer(data: data))
        )
    }

    func getModel(request: Request, context: some RequestContext) async throws -> Response {
        let modelId = context.parameters.get("model_id") ?? ""
        let models = try await fetchModels()
        guard let model = models.first(where: { $0.id == modelId }) else {
            let error = OpenAIErrorResponse(
                error: OpenAIError(
                    message: "The model '\(modelId)' does not exist",
                    type: "invalid_request_error",
                    code: "model_not_found"
                )
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = .sortedKeys
            let data = try encoder.encode(error)
            return Response(
                status: .notFound,
                headers: [.contentType: "application/json"],
                body: .init(byteBuffer: ByteBuffer(data: data))
            )
        }

        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        let data = try encoder.encode(model)
        return Response(
            status: .ok,
            headers: [.contentType: "application/json"],
            body: .init(byteBuffer: ByteBuffer(data: data))
        )
    }

    // MARK: - Fetch SYSTEM_DEFINED Inference Profiles (paginated)

    private func fetchSystemDefinedInferenceProfiles() async -> [InferenceProfileSummary] {
        var allProfiles: [InferenceProfileSummary] = []
        var nextToken: String? = nil

        repeat {
            // Build URL using URLComponents with percentEncodedQueryItems.
            // This gives us full control over encoding — we encode the token value
            // ourselves once, and URLComponents passes it through verbatim without
            // re-encoding. SotoSignerV4 then signs the URL exactly as constructed.
            //
            // Params in ASCII-sorted order as required by SigV4: maxResults < nextToken < typeEquals
            var components = URLComponents()
            components.scheme = "https"
            components.host = signingClient.controlPlaneHost
            components.path = "/inference-profiles"

            // Encode a single query value: encode everything except unreserved chars.
            // This matches SigV4's own encoding rules for query string values.
            let unreserved = CharacterSet.alphanumerics.union(.init(charactersIn: "-._~"))
            func encodeValue(_ s: String) -> String {
                s.addingPercentEncoding(withAllowedCharacters: unreserved) ?? s
            }

            var encodedItems: [String] = [
                "maxResults=100",
            ]
            if let token = nextToken {
                encodedItems.append("nextToken=\(encodeValue(token))")
            }
            encodedItems.append("typeEquals=SYSTEM_DEFINED")

            // percentEncodedQuery bypasses URLComponents' own encoding entirely
            components.percentEncodedQuery = encodedItems.joined(separator: "&")

            guard let url = components.url else {
                logger.warning("Failed to build inference profiles URL")
                break
            }

            logger.trace("Fetching inference profiles", metadata: ["url": "\(url.absoluteString)"])

            var headers = HTTPHeaders()
            headers.add(name: "Host", value: signingClient.controlPlaneHost)
            headers.add(name: "Accept", value: "application/json")

            let signedHeaders: HTTPHeaders
            do {
                signedHeaders = try await signingClient.signRequest(
                    url: url,
                    method: .GET,
                    headers: headers,
                    body: nil
                )
            } catch {
                logger.warning("Failed to sign inference profiles request: \(error)")
                break
            }

            var request = HTTPClientRequest(url: url.absoluteString)
            request.method = .GET
            request.headers = signedHeaders

            let response: HTTPClientResponse
            let body: ByteBuffer
            do {
                response = try await httpClient.execute(request, timeout: requestTimeout)
                body = try await response.body.collect(upTo: 2 * 1024 * 1024)
            } catch {
                logger.warning("HTTP request for inference profiles failed: \(error)")
                break
            }

            let statusCode = response.status.code
            if let bodyStr = body.getString(at: body.readerIndex, length: body.readableBytes) {
                logger.debug(
                    "Inference profiles raw response",
                    metadata: [
                        "status": "\(statusCode)",
                        "body": "\(bodyStr.prefix(500))",
                    ]
                )
            }

            guard (200..<300).contains(statusCode) else {
                logger.warning("Bedrock returned non-2xx for inference profiles", metadata: ["status": "\(statusCode)"])
                break
            }

            do {
                let decoded = try JSONDecoder().decode(ListInferenceProfilesResponse.self, from: body)
                logger.trace(
                    "Fetched inference profiles page",
                    metadata: [
                        "count": "\(decoded.inferenceProfileSummaries.count)",
                        "hasNextToken": "\(decoded.nextToken != nil)",
                    ]
                )
                allProfiles.append(contentsOf: decoded.inferenceProfileSummaries)
                nextToken = decoded.nextToken
            } catch {
                logger.warning("Failed to decode inference profiles response: \(error)")
                break
            }

        } while nextToken != nil

        logger.debug("Total SYSTEM_DEFINED inference profiles fetched: \(allProfiles.count)")
        return allProfiles
    }

    // MARK: - Fallback: ListFoundationModels

    private func fetchFoundationModels() async throws -> [Model] {
        let urlString = "https://\(signingClient.controlPlaneHost)/foundation-models?byProvider=Anthropic"
        guard let url = URL(string: urlString) else {
            throw ModelError.invalidURL(urlString)
        }

        var headers = HTTPHeaders()
        headers.add(name: "Host", value: signingClient.controlPlaneHost)
        headers.add(name: "Accept", value: "application/json")

        let signedHeaders = try await signingClient.signRequest(
            url: url,
            method: .GET,
            headers: headers,
            body: nil
        )

        var request = HTTPClientRequest(url: urlString)
        request.method = .GET
        request.headers = signedHeaders

        let response = try await httpClient.execute(request, timeout: requestTimeout)
        guard (200..<300).contains(response.status.code) else {
            throw ModelError.bedrockRequestFailed(Int(response.status.code))
        }

        let body = try await response.body.collect(upTo: 1024 * 1024)
        let decoded = try JSONDecoder().decode(ListFoundationModelsResponse.self, from: body)

        var models: [Model] = []
        var mapping: [String: String] = [:]

        for summary in decoded.modelSummaries where summary.modelLifecycle?.status == "ACTIVE" {
            let openAIId = translateModelId(summary.modelId)
            let model = Model(
                id: openAIId,
                object: "model",
                created: extractCreatedTimestamp(from: summary.modelId),
                ownedBy: summary.providerName.lowercased()
            )
            models.append(model)
            mapping[openAIId] = summary.modelId
        }

        models.sort { $0.created > $1.created }
        await cache.set(models, mapping: mapping)
        return models
    }

    // MARK: - Translation Helpers (used by fallback path)

    func translateModelId(_ bedrockId: String) -> String {
        var id = bedrockId
        if id.hasPrefix("anthropic.") {
            id = String(id.dropFirst("anthropic.".count))
        }
        if let range = id.range(of: #"-v\d+:\d+$"#, options: .regularExpression) {
            id = String(id[id.startIndex..<range.lowerBound])
        }
        return id
    }

    func extractCreatedTimestamp(from modelId: String) -> Int {
        guard let range = modelId.range(of: #"\d{8}"#, options: .regularExpression) else {
            return 0
        }
        let dateString = String(modelId[range])
        guard dateString.count == 8 else { return 0 }

        let yearStr = dateString.prefix(4)
        let monthStr = dateString.dropFirst(4).prefix(2)
        let dayStr = dateString.dropFirst(6).prefix(2)

        guard let year = Int(yearStr),
              let month = Int(monthStr),
              let day = Int(dayStr),
              (1970...2100).contains(year),
              (1...12).contains(month),
              (1...31).contains(day)
        else { return 0 }

        return utcTimestamp(year: year, month: month, day: day)
    }

    private func utcTimestamp(year: Int, month: Int, day: Int) -> Int {
        let cumulativeDays = [0, 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
        let isLeapYear = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
        let leapAdjustment = (month > 2 && isLeapYear) ? 1 : 0
        let leapYearsBefore = { (y: Int) -> Int in (y / 4) - (y / 100) + (y / 400) }
        let daysInPriorYears = 365 * (year - 1970) + leapYearsBefore(year - 1) - leapYearsBefore(1969)
        let totalDays = daysInPriorYears + cumulativeDays[month] + day - 1 + leapAdjustment
        return totalDays * 86400
    }
}

// MARK: - Errors

enum ModelError: Error {
    case invalidURL(String)
    case bedrockRequestFailed(Int)
    case modelNotFound(String)
}
